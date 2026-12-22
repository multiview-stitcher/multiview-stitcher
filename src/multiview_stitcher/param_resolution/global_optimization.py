import copy
import logging

import networkx as nx
import numpy as np
import pandas as pd
from skimage.transform import EuclideanTransform, SimilarityTransform

from multiview_stitcher import mv_graph, param_utils, transformation
from multiview_stitcher.transforms import AffineTransform
from .utils import get_beads_graph_from_reg_graph, get_graph_ndim

logger = logging.getLogger(__name__)


def groupwise_resolution_global_optimization(
    g_reg,
    reference_view=None,
    transform="translation",
    max_iter=None,
    rel_tol=None,
    abs_tol=None,
):
    """
    Get final transform parameters by global optimization.

    Output parameters P for each view map coordinates in the view
    into the coordinates of a new coordinate system.

    Strategy:
    - for each pairwise registration, compute virtual pairs of beads
        - fixed view: take bounding box corners
        - moving view: transform fixed view corners using inverse of pairwise transform
    - determine optimal transformations in an iterative manner

    Two loops:
    - outer loop: loop over different sets of edges (start with all edges):
        - set transforms of all nodes to identity
        - perform inner loop
        - determine whether result is good enough
        - if not, remove edges based on criterion
        - repeat
    - inner loop: given a set of edges, optimise the transformations of each node
        - for each node, compute the transform that minimizes the distance between
            its virtual beads and associated virtual beads in overlapping views
        - assign the computed transform to the view

    Terms:
    - "edge residual": mean distance between pair of virtual beads
        associated with a registration edge

    References:
    - https://imagej.net/imagej-wiki-static/SPIM_Registration_Method
    - BigStitcher publication: https://www.nature.com/articles/s41592-019-0501-0#Sec2
      - Supplementary Note 2

    Parameters
    ----------
    g_reg : nx.Graph
        Registration graph for a single connected component and a single timepoint.
        Nodes correspond to views and edges to pairwise registrations between views.
    reference_view : hashable, optional
        Identifier of the reference view which keeps its transformation fixed (typically
        its transform is the identity in the final global coordinate system). If ``None``,
        a default reference view is chosen.
    transform : str
        Transformation type ('translation', 'rigid', 'similarity' or 'affine').
    max_iter : int, optional
        Maximum number of iterations of the inner optimization loop.
    rel_tol : float, optional
        Convergence criterion for the inner loop: relative improvement of the maximum
        edge residual below which the loop stops. By default 1e-4.
    abs_tol : float, optional
        Convergence criterion for the outer loop: absolute value of the maximum edge
        residual below which the loop stops. By default the diagonal of the voxel size
        (max over tiles).

    Returns
    -------
    dict
        Dictionary containing the final transform parameters for each view
    """

    if not g_reg.number_of_edges():
        ndim = get_graph_ndim(g_reg)
        params = {
            node: param_utils.identity_transform(ndim)
            for node in g_reg.nodes
        }
        info_dict = {
            "metrics": None,
            "used_edges": [],
        }
        return params, info_dict

    if max_iter is None:
        max_iter = 500
        logger.info("Global optimization: setting max_iter to %s", max_iter)
    if rel_tol is None:
        rel_tol = 1e-4
        logger.info("Global optimization: setting rel_tol to %s", rel_tol)

    ndim = g_reg.edges[list(g_reg.edges)[0]]["transform"].shape[-1] - 1

    # if abs_tol is None, assign multiple of voxel diagonal
    if abs_tol is None:
        abs_tol = np.max(
            [
                1.0
                * np.sum(
                    [
                        v**2
                        for v in g_reg.nodes[n]["stack_props"][
                            "spacing"
                        ].values()
                    ]
                )
                ** 0.5
                for n in g_reg.nodes
            ]
        )
        # log without using f strings
        logger.info("Global optimization: setting abs_tol to %s", abs_tol)

    params = {nodes: None for nodes in g_reg.nodes}
    all_dfs = []
    g_reg_subgraph = g_reg

    if reference_view is not None and reference_view in g_reg_subgraph.nodes:
        ref_node = reference_view
    else:
        ref_node = mv_graph.get_node_with_maximal_edge_weight_sum_from_graph(
            g_reg_subgraph, weight_key="quality"
        )

    # Optimize on the virtual bead graph derived from the pairwise registrations.
    g_beads_subgraph = get_beads_graph_from_reg_graph(
        g_reg_subgraph, ndim=ndim
    )

    cc_params, cc_df, cc_g_opt = optimize_bead_subgraph(
        g_beads_subgraph,
        transform,
        ref_node,
        max_iter,
        rel_tol,
        abs_tol,
    )

    g_opt_t0 = cc_g_opt

    for node in g_reg_subgraph.nodes:
        params[node] = cc_params[node]

    if cc_df is not None:
        all_dfs.append(cc_df)

    all_dfs = [df for df in all_dfs if df is not None]
    df = pd.concat(all_dfs) if len(all_dfs) else None

    info_dict = {
        "metrics": df,
        "used_edges": [tuple(sorted(e)) for e in g_opt_t0.edges],
    }

    return params, info_dict


def optimize_bead_subgraph(
    g_beads_subgraph,
    transform,
    ref_node,
    max_iter,
    rel_tol,
    abs_tol,
):
    """
    Optimize the virtual bead graph.

    Two loops:

    - outer loop: loop over different sets of edges:
        - start with all edges
        - determine whether result is good enough
        - if not, remove edges based on criterion
    - inner loop: given a set of edges, optimise the transformations of each node
        - for each node, compute the transform that minimizes the distance between
            its virtual beads and associated virtual beads in overlapping views
        - assign the computed transform to the view

    Terms:
    - "edge residual": mean distance between pair of virtual beads
        associated with a registration edge

    Parameters
    ----------
    g_beads_subgraph : nx.Graph
        Virtual bead graph
    transform : str
        Transformation type ('translation', 'rigid', 'similarity' or 'affine')
    ref_node : int
        Reference node which keeps its transformation fixed
    max_iter : int, optional
        Maximum number of iterations of inner loop
    rel_tol : float, optional
        Convergence criterion for inner loop: relative improvement of max edge residual below which loop stops.
    abs_tol : float, optional
        Convergence criterion for outer loop: absolute value of max edge residual below which loop stops.
    Returns
    -------
    tuple
        (params, df, g_beads_subgraph)
    """

    g_beads_subgraph = copy.deepcopy(g_beads_subgraph)

    # this makes node labels directly usable as indices
    # (for optimisation purposes)
    mapping = {n: i for i, n in enumerate(g_beads_subgraph.nodes)}
    inverse_mapping = dict(enumerate(g_beads_subgraph.nodes))

    # relabel nodes, and the reference with them: it is compared with the
    # relabelled indices below, so in a component whose views are not
    # labelled 0..n-1 the old label would fix another view
    nx.relabel_nodes(g_beads_subgraph, mapping, copy=False)
    ref_node = mapping[ref_node]
    # relabel bead dicts
    for e in g_beads_subgraph.edges:
        g_beads_subgraph.edges[e]["beads"] = {
            mapping[k]: v
            for k, v in g_beads_subgraph.edges[e]["beads"].items()
        }

    # calculate an order of views by descending connectivity / number of links
    centralities = nx.degree_centrality(g_beads_subgraph)
    sorted_nodes = sorted(centralities, key=centralities.get, reverse=True)

    ndim = (
        g_beads_subgraph.nodes[list(g_beads_subgraph.nodes)[0]][
            "affine"
        ].shape[-1]
        - 1
    )

    is_translation = transform.lower() == "translation"

    if is_translation:
        # the translation estimate (mean displacement) is inlined in
        # the inner loop, avoiding transform object overhead per node
        transform_generator = None
    elif transform.lower() == "rigid":
        transform_generator = EuclideanTransform(dimensionality=ndim)
    elif transform.lower() == "similarity":
        transform_generator = SimilarityTransform(dimensionality=ndim)
    elif transform.lower() == "affine":
        transform_generator = AffineTransform(dimensionality=ndim)
    else:
        raise ValueError(
            f"Unknown transformation type in parameter resolution: {transform}"
        )

    all_nodes = list(mapping.values())

    new_affines = np.array(
        [
            param_utils.matmul_xparams(
                param_utils.identity_transform(ndim),
                g_beads_subgraph.nodes[n]["affine"],
            ).data
            for n in all_nodes
        ]
    )

    mean_residuals = []
    max_residuals = []

    total_iterations = 0

    if is_translation:
        _update_mat = np.eye(ndim + 1)

    # first loop: iterate until max / mean residual ratio is below threshold
    while True:
        edges = list(g_beads_subgraph.edges)

        if not len(edges):
            break

        node_edges = [list(g_beads_subgraph.edges(n)) for n in all_nodes]

        node_beads = [
            np.concatenate(
                [g_beads_subgraph.edges[e]["beads"][n] for e in node_edges[n]],
                axis=0,
            )
            for n in all_nodes
        ]

        node_beads = [
            np.concatenate([nb, np.ones((len(nb), 1))], axis=1)
            for nb in node_beads
        ]

        adj_nodes = [
            [n for e in node_edges[cn] for n in e if n != cn]
            for cn in all_nodes
        ]

        adj_beads = [
            [
                g_beads_subgraph.edges[e]["beads"][n]
                for e in node_edges[cn]
                for n in e
                if n != cn
            ]
            for cn in all_nodes
        ]

        adj_beads = [
            [
                np.concatenate([abb, np.ones((len(abb), 1))], axis=1)
                for abb in ab
            ]
            for ab in adj_beads
        ]

        edge_node1_idx = np.array([e[0] for e in edges], dtype=np.int64)
        edge_node2_idx = np.array([e[1] for e in edges], dtype=np.int64)

        _b1_list, _b2_list = [], []
        for e in edges:
            b1 = g_beads_subgraph.edges[e]["beads"][e[0]]
            b2 = g_beads_subgraph.edges[e]["beads"][e[1]]
            _b1_list.append(
                np.concatenate([b1, np.ones((len(b1), 1))], axis=1)
            )
            _b2_list.append(
                np.concatenate([b2, np.ones((len(b2), 1))], axis=1)
            )

        # stacking into one (n_edges, n_beads, ndim + 1) array requires a
        # uniform bead count per edge (currently always true: virtual beads
        # are overlap bbox vertices); otherwise fall back to per-edge arrays
        uniform_beads = len({len(b) for b in _b1_list}) == 1
        if uniform_beads:
            edge_b1_h = np.array(_b1_list)
            edge_b2_h = np.array(_b2_list)

        prev_residuals_flat = None

        # second loop: optimise transformations of each node
        for iteration in range(max_iter):
            for curr_node in sorted_nodes:
                if not len(node_edges[curr_node]):
                    continue

                node_pts = (
                    new_affines[curr_node] @ node_beads[curr_node].T
                ).T[:, :-1]

                adj_pts = np.concatenate(
                    [
                        (new_affines[an] @ adj_beads[curr_node][ian].T).T
                        for ian, an in enumerate(adj_nodes[curr_node])
                    ],
                    axis=0,
                )[:, :-1]

                if curr_node != ref_node:
                    if is_translation:
                        # the mean, as np.mean computes it, without its
                        # per-call overhead
                        translation = np.add.reduce(
                            adj_pts - node_pts, axis=0
                        ) / len(node_pts)
                        _update_mat[:ndim, ndim] = translation
                        new_affines[curr_node] = (
                            _update_mat @ new_affines[curr_node]
                        )
                    else:
                        transform_generator.estimate(node_pts, adj_pts)
                        new_affines[curr_node] = (
                            transform_generator.params
                            @ new_affines[curr_node]
                        )

                total_iterations += 1

            # calculate edge residuals, batched over all edges
            if uniform_beads:
                pts1 = np.einsum(
                    "eij,ebj->ebi", new_affines[edge_node1_idx], edge_b1_h
                )[:, :, :-1]
                pts2 = np.einsum(
                    "eij,ebj->ebi", new_affines[edge_node2_idx], edge_b2_h
                )[:, :, :-1]
                residuals = np.linalg.norm(pts1 - pts2, axis=2)
                per_edge_residuals = list(residuals)
                # the same values as the per-edge calls below
                per_edge_mean_residuals = np.mean(residuals, axis=1)
                max_residual = np.max(residuals)
            else:
                per_edge_residuals = [
                    np.linalg.norm(
                        (new_affines[i1] @ b1.T).T[:, :-1]
                        - (new_affines[i2] @ b2.T).T[:, :-1],
                        axis=1,
                    )
                    for i1, i2, b1, b2 in zip(
                        edge_node1_idx, edge_node2_idx, _b1_list, _b2_list
                    )
                ]

                per_edge_mean_residuals = [
                    np.mean(r) for r in per_edge_residuals
                ]
                max_residual = np.max([np.max(r) for r in per_edge_residuals])

            mean_residuals.append(np.mean(list(per_edge_mean_residuals)))
            max_residuals.append(max_residual)

            edge_residuals = dict(zip(edges, per_edge_residuals))

            logger.debug(
                "Glob opt iter %s, mean residual %s, max residual %s",
                iteration,
                mean_residuals[-1],
                max_residuals[-1],
            )

            curr_residuals_flat = np.concatenate(per_edge_residuals)

            # check for convergence
            if iteration > 5:
                if max_residuals[-1] > 0:
                    max_rel_change = np.max(
                        np.abs(curr_residuals_flat - prev_residuals_flat)
                        / max_residuals[-1]
                    )
                else:
                    max_rel_change = 0.0

                # check if max relative change is below rel_tol
                if max_rel_change < rel_tol:
                    break

            prev_residuals_flat = curr_residuals_flat

        # keep parameters after one iteration if there are
        # less than two edges
        if len(list(g_beads_subgraph.edges)) < 2:
            break

        edges = list(g_beads_subgraph.edges)
        if max_residuals[-1] < abs_tol:
            edge_to_remove = None
        else:
            edge_residual_values = [
                # (1 / float(g_beads_subgraph.edges[e]["overlap"])) ** 2
                (1 - float(g_beads_subgraph.edges[e]["quality"])) ** 2
                * np.sqrt(np.max(edge_residuals[e]))
                * np.log10(
                    np.max(
                        [len(list(g_beads_subgraph.neighbors(n))) for n in e]
                    )
                )
                for e in edges
            ]

            residual_order = np.argsort(edge_residual_values)[::-1]
            # find first node which had more than one edge and
            # cutting it would leave its nodes in separate connected components
            candidate_ind = 0
            found = False
            while True:
                edge_to_remove = edges[residual_order[candidate_ind]]
                nodes = list(edge_to_remove)
                # only the connectivity is needed here: a graph with the
                # same nodes and edges, without their data
                tmp_subgraph = nx.Graph()
                tmp_subgraph.add_nodes_from(g_beads_subgraph.nodes)
                tmp_subgraph.add_edges_from(g_beads_subgraph.edges)
                tmp_subgraph.remove_edge(*edge_to_remove)
                ccs = list(nx.connected_components(tmp_subgraph))
                cc_ind_node1 = [
                    i for i, cc in enumerate(ccs) if nodes[0] in cc
                ][0]
                if nodes[1] in ccs[cc_ind_node1]:
                    found = True
                    break
                if candidate_ind == len(residual_order) - 1:
                    break
                candidate_ind += 1

            if not found:
                edge_to_remove = None

        logger.debug("Glob opt iter %s", iteration)
        logger.debug(
            "Max and mean residuals: %s \t %s",
            max_residuals[-1],
            mean_residuals[-1],
        )

        if edge_to_remove is not None:
            g_beads_subgraph.remove_edge(*edge_to_remove)

            logger.debug(
                "Removing edge %s and restarting glob opt.", edge_to_remove
            )
        else:
            logger.info(
                "Finished glob opt. Max and mean residuals: %s \t %s",
                max_residuals[-1],
                mean_residuals[-1],
            )
            break

    if total_iterations:
        for n in all_nodes:
            # assign new affines to nodes
            g_beads_subgraph.nodes[n]["affine"] = new_affines[n]

        # assign residuals to edges
        for e, residual in edge_residuals.items():
            g_beads_subgraph.edges[e]["residual"] = np.mean(residual)

    # undo node relabeling
    # skip bead dict unrelabeling, as it is not needed
    nx.relabel_nodes(g_beads_subgraph, inverse_mapping, copy=False)

    df = pd.DataFrame(
        {
            "mean_residual": mean_residuals,
            "max_residual": max_residuals,
            "iteration": np.arange(len(mean_residuals)),
        }
    )

    params = {
        node: param_utils.affine_to_xaffine(
            g_beads_subgraph.nodes[node]["affine"]
        )
        for node in g_beads_subgraph.nodes
    }
    return params, df, g_beads_subgraph
