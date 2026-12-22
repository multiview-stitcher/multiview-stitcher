import numpy as np
import pytest
import xarray as xr
from scipy.spatial.transform import Rotation
import networkx as nx

from multiview_stitcher import (
    msi_utils,
    mv_graph,
    param_resolution,
    param_utils,
    registration,
    sample_data,
    spatial_image_utils,
)
from multiview_stitcher.io import METADATA_TRANSFORM_KEY


def _rotation_matrix_2d(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


def _apply_noise_to_affine(
    affine, ndim, rng, t_sigma, rot_sigma, scale_sigma
):
    linear = affine[:ndim, :ndim]
    trans = affine[:ndim, ndim]

    if rot_sigma > 0:
        if ndim == 2:
            theta = rng.normal(0.0, rot_sigma)
            rot = _rotation_matrix_2d(theta)
        else:
            rotvec = rng.normal(0.0, rot_sigma, size=3)
            rot = Rotation.from_rotvec(rotvec).as_matrix()
    else:
        rot = np.eye(ndim)

    if scale_sigma > 0:
        scale = np.exp(rng.normal(0.0, scale_sigma))
    else:
        scale = 1.0

    noisy = affine.copy()
    noisy[:ndim, :ndim] = (scale * rot) @ linear
    noisy[:ndim, ndim] = trans + rng.normal(0.0, t_sigma, size=ndim)
    return noisy


def _build_synthetic_graph(
    ndim,
    grid_shape,
    mode,
    rng,
    noise_params,
    outlier_fraction=0.0,
):
    g_reg = nx.Graph()
    coords_to_node = {}
    node_to_coords = {}

    idx = 0
    for coords in np.ndindex(grid_shape):
        coords_to_node[coords] = idx
        node_to_coords[idx] = np.array(coords, dtype=float)
        g_reg.add_node(idx)
        idx += 1

    gt_affines = {}
    for node, coords in node_to_coords.items():
        if node == 0:
            affine = np.eye(ndim + 1, dtype=float)
        else:
            translation = coords * 10.0 + rng.normal(0.0, 0.1, size=ndim)
            if mode == "translation":
                rot = np.eye(ndim)
                scale = 1.0
            else:
                if ndim == 2:
                    theta = rng.normal(0.0, 0.03)
                    rot = _rotation_matrix_2d(theta)
                else:
                    rotvec = rng.normal(0.0, 0.03, size=3)
                    rot = Rotation.from_rotvec(rotvec).as_matrix()
                scale = (
                    np.exp(rng.normal(0.0, 0.02))
                    if mode == "similarity"
                    else 1.0
                )
            affine = np.eye(ndim + 1, dtype=float)
            affine[:ndim, :ndim] = scale * rot
            affine[:ndim, ndim] = translation
        gt_affines[node] = affine

    edges = []
    for coords, u in coords_to_node.items():
        for axis in range(ndim):
            neighbor = list(coords)
            neighbor[axis] += 1
            if neighbor[axis] < grid_shape[axis]:
                v = coords_to_node[tuple(neighbor)]
                edges.append((u, v))

    n_outliers = int(len(edges) * outlier_fraction)
    outlier_idx = set()
    if n_outliers:
        outlier_idx = set(
            rng.choice(len(edges), size=n_outliers, replace=False)
        )

    bbox = xr.DataArray(
        np.stack([np.zeros(ndim), np.ones(ndim)]),
        dims=["point_index", "dim"],
    )

    normal_noise = noise_params["normal"]
    outlier_noise = noise_params["outlier"]

    for idx, (u, v) in enumerate(edges):
        affine_uv = np.linalg.inv(gt_affines[v]) @ gt_affines[u]
        if idx in outlier_idx:
            params = outlier_noise
        else:
            params = normal_noise
        affine_uv = _apply_noise_to_affine(
            affine_uv,
            ndim,
            rng,
            params["t_sigma"],
            params["rot_sigma"],
            params["scale_sigma"],
        )
        g_reg.add_edge(
            u,
            v,
            transform=param_utils.affine_to_xaffine(affine_uv),
            quality=1.0,
            overlap=1.0,
            bbox=bbox,
        )

    return g_reg, gt_affines


def _make_grid_msims(
    tiles_x, tiles_y, tiles_z=1, ndim=2, tile_size=64, overlap=16
):
    sims = sample_data.generate_tiled_dataset(
        ndim=ndim,
        N_t=1,
        N_c=1,
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        tiles_z=tiles_z,
        overlap=overlap,
    )
    sims = [
        spatial_image_utils.sim_sel_coords(
            sim, {"c": sim.coords["c"][0], "t": sim.coords["t"][0]}
        )
        for sim in sims
    ]
    return [msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims]


def _build_ground_truth_from_msims(msims, transform, rng, rot_sigma, scale_sigma):
    gt_params = {}
    bbox = None
    for idx, msim in enumerate(msims):
        sim = msi_utils.get_sim_from_msim(msim)
        stack_props = spatial_image_utils.get_stack_properties_from_sim(
            sim, asarray=True
        )
        origin = stack_props["origin"]
        spacing = stack_props["spacing"]
        shape = stack_props["shape"]
        ndim = origin.shape[0]
        extent = shape * spacing
        bbox = xr.DataArray(
            np.stack([np.zeros_like(extent), extent]),
            dims=["point_index", "dim"],
        )

        if transform == "translation":
            linear = np.eye(ndim)
        else:
            if ndim == 2:
                theta = rng.normal(0.0, rot_sigma)
                linear = _rotation_matrix_2d(theta)
            else:
                rotvec = rng.normal(0.0, rot_sigma, size=3)
                linear = Rotation.from_rotvec(rotvec).as_matrix()
            if transform == "similarity":
                scale = np.exp(rng.normal(0.0, scale_sigma))
                linear = scale * linear

        affine = np.eye(ndim + 1, dtype=float)
        affine[:ndim, :ndim] = linear
        affine[:ndim, ndim] = origin
        gt_params[idx] = param_utils.affine_to_xaffine(affine)

    return gt_params, bbox


def _add_noisy_pairwise_transforms(
    g_base,
    gt_params,
    bbox,
    rng,
    transform,
    trans_sigma_px=0.25,
    rot_sigma=0.005,
    scale_sigma=0.005,
):
    g_reg = g_base.copy()
    sample_affine = np.asarray(next(iter(gt_params.values())))
    ndim = sample_affine.shape[0] - 1
    spacing = np.ones(ndim)
    for edge in g_reg.edges:
        u, v = sorted(edge)
        gt_u = np.asarray(gt_params[u])
        gt_v = np.asarray(gt_params[v])
        pairwise = np.linalg.inv(gt_v) @ gt_u

        noise = np.eye(ndim + 1, dtype=float)
        if transform in ("rigid", "similarity"):
            if ndim == 2:
                theta = rng.normal(0.0, rot_sigma)
                rot = _rotation_matrix_2d(theta)
            else:
                rotvec = rng.normal(0.0, rot_sigma, size=3)
                rot = Rotation.from_rotvec(rotvec).as_matrix()
            scale = 1.0
            if transform == "similarity":
                scale = np.exp(rng.normal(0.0, scale_sigma))
            noise[:ndim, :ndim] = scale * rot
        noise[:ndim, ndim] = (
            rng.normal(0.0, trans_sigma_px, size=ndim) * spacing
        )

        noisy = noise @ pairwise
        g_reg.edges[edge]["transform"] = param_utils.affine_to_xaffine(
            noisy
        )
        g_reg.edges[edge]["quality"] = 1.0
        g_reg.edges[edge]["overlap"] = g_reg.edges[edge].get("overlap", 1.0)
        g_reg.edges[edge]["bbox"] = bbox
    return g_reg


def _rebase_params(params, reference_node):
    ref = np.asarray(params[reference_node])
    inv_ref = np.linalg.inv(ref)
    return {node: inv_ref @ np.asarray(mat) for node, mat in params.items()}


def _rms_component_errors(params, gt_params, reference_node=0):
    params_rel = _rebase_params(params, reference_node)
    gt_rel = _rebase_params(gt_params, reference_node)

    sample_affine = next(iter(params_rel.values()))
    ndim = sample_affine.shape[0] - 1

    t_errors = []
    r_errors = []
    s_errors = []
    for node in params_rel:
        est = params_rel[node]
        gt = gt_rel[node]

        t_errors.append(np.sum((est[:ndim, ndim] - gt[:ndim, ndim]) ** 2))

        if ndim == 2:
            est_theta = np.arctan2(est[1, 0], est[0, 0])
            gt_theta = np.arctan2(gt[1, 0], gt[0, 0])
            r_errors.append((est_theta - gt_theta) ** 2)
        else:
            est_rot = Rotation.from_matrix(est[:ndim, :ndim])
            gt_rot = Rotation.from_matrix(gt[:ndim, :ndim])
            delta = est_rot * gt_rot.inv()
            r_errors.append(np.linalg.norm(delta.as_rotvec()) ** 2)

        est_scale = np.mean(
            np.linalg.svd(est[:ndim, :ndim], compute_uv=False)
        )
        gt_scale = np.mean(
            np.linalg.svd(gt[:ndim, :ndim], compute_uv=False)
        )
        s_errors.append((est_scale - gt_scale) ** 2)

    return (
        float(np.sqrt(np.mean(t_errors))),
        float(np.sqrt(np.mean(r_errors))),
        float(np.sqrt(np.mean(s_errors))),
    )


def _make_sample_msims(tiles_x=3, tiles_y=1):
    sims = sample_data.generate_tiled_dataset(
        ndim=2,
        N_t=1,
        N_c=1,
        tile_size=15,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        tiles_z=1,
        overlap=5,
    )

    sims = [
        spatial_image_utils.sim_sel_coords(sim, {"c": sim.coords["c"][0]})
        for sim in sims
    ]

    return [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]


@pytest.mark.parametrize(
    """
    transform,
    """,
    ["translation", "rigid", "similarity", "affine"],
)
def test_global_optimization(transform):
    """
    Test the global optimization function.
    Currently only tests that the function runs without errors.
    """

    msims = _make_sample_msims()

    params = registration.register(
        msims,
        reg_channel_index=0,
        transform_key=METADATA_TRANSFORM_KEY,
        pairwise_reg_func=registration.phase_correlation_registration,
        new_transform_key="affine_registered",
        groupwise_resolution_method="global_optimization",
        groupwise_resolution_kwargs={"transform": transform},
    )

    if transform == "translation":
        for p in params:
            assert np.allclose(p.sel(t=0).data[:2, :2], np.eye(2))


@pytest.mark.parametrize(
    "method",
    [
        "shortest_paths",
        "global_optimization",
        "linear_two_pass",
    ],
)
def test_edge_residual_calculation(method):
    """
    Verify that edge residuals are ~0 for edges used by shortest-path
    resolution and non-zero for unused edges on a randomized graph.
    """
    np.random.seed(0)
    msims = _make_sample_msims(tiles_x=3, tiles_y=3)
    g_reg = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )

    bbox = xr.DataArray(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        dims=["point_index", "dim"],
    )
    for e in g_reg.edges:
        g_reg.edges[e]["transform"] = param_utils.affine_to_xaffine(
            param_utils.random_affine(
                ndim=2,
                translation_scale=5,
                rotation_scale=0.01,
                scale_scale=0.02,
            )
        )
        g_reg.edges[e]["quality"] = 1.0
        g_reg.edges[e]["overlap"] = 1.0
        g_reg.edges[e]["bbox"] = bbox

    _, info = param_resolution.groupwise_resolution(
        g_reg, method=method, reference_view=0
    )
    residuals = info["edge_residuals"][0]
    used_edges = {
        tuple(sorted(e)) for e in info["used_edges"][0]
    }
    unused_edges = {
        tuple(sorted(e)) for e in g_reg.edges
    } - used_edges


    if method == "shortest_paths":
        for e in used_edges:
            assert np.isclose(residuals[e], 0.0, atol=1e-6)
        for e in unused_edges:
            assert residuals[e] > 1e-5
    else:
        assert np.min([list(residuals[e] for e in used_edges)]) > 0


@pytest.mark.parametrize(
    "method",
    [
        "shortest_paths",
        "global_optimization",
        "linear_two_pass",
    ],
)
def test_bad_edge_is_not_used(method):
    """
    Verify that an obviously bad edge is excluded from used edges.
    """
    np.random.seed(1)
    msims = _make_sample_msims(tiles_x=3, tiles_y=3)
    g_reg = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )

    bbox = xr.DataArray(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        dims=["point_index", "dim"],
    )
    for e in g_reg.edges:
        g_reg.edges[e]["transform"] = param_utils.affine_to_xaffine(
            param_utils.random_affine(
                ndim=2,
                translation_scale=2,
                rotation_scale=0.01,
                scale_scale=0.02,
            )
        )
        g_reg.edges[e]["quality"] = 1.0
        g_reg.edges[e]["overlap"] = 1.0
        g_reg.edges[e]["bbox"] = bbox

    candidate_edges = [
        e
        for e in g_reg.edges
        if g_reg.degree[e[0]] > 1 and g_reg.degree[e[1]] > 1
    ]
    bad_edge = candidate_edges[0]
    g_reg.edges[bad_edge]["quality"] = 0.01
    bad_transform = param_utils.affine_to_xaffine(np.eye(3))
    bad_transform.data = bad_transform.data.copy()
    bad_transform.data[..., 0, -1] = 100.0
    bad_transform.data[..., 1, -1] = 100.0
    g_reg.edges[bad_edge]["transform"] = bad_transform

    _, info = param_resolution.groupwise_resolution(
        g_reg, method=method, reference_view=0
    )
    used_edges = {
        tuple(sorted(e)) for e in info["used_edges"][0]
    }

    assert tuple(sorted(bad_edge)) not in used_edges


@pytest.mark.parametrize(
    """
    groupwise_resolution_method,
    """,
    [
        "shortest_paths",
        "global_optimization",
        "linear_two_pass",
    ],
)
def test_cc_registration(
    groupwise_resolution_method,
):
    # Generate a cc
    sims = sample_data.generate_tiled_dataset(
        ndim=2,
        N_t=2,
        N_c=2,
        tile_size=15,
        tiles_x=3,
        tiles_y=1,
        tiles_z=1,
        overlap=5,
    )

    # remove last tile from cc
    sims[2] = sims[2].assign_coords(
        {"y": sims[2].coords["y"] + max(sims[2].coords["y"]) + 1}
    )

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    # Run registration
    params = registration.register(
        msims,
        reg_channel_index=0,
        transform_key=METADATA_TRANSFORM_KEY,
        pairwise_reg_func=registration.phase_correlation_registration,
        new_transform_key="affine_registered",
        groupwise_resolution_method=groupwise_resolution_method,
    )

    assert len(params) == 3


@pytest.mark.parametrize(
    """
    groupwise_resolution_method,
    """,
    [
        "shortest_paths",
        "global_optimization",
        "linear_two_pass",
    ],
)
def test_manual_pair_registration(
    groupwise_resolution_method,
):
    # Generate a cc
    sims = sample_data.generate_tiled_dataset(
        ndim=2,
        N_t=2,
        N_c=2,
        tile_size=15,
        tiles_x=2,
        tiles_y=3,
        tiles_z=1,
        overlap=5,
    )

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    # choose pairs which do not represent continuous indices
    pairs = [(1, 3), (3, 2), (2, 5)]

    # Run registration
    params = registration.register(
        msims,
        reg_channel_index=0,
        transform_key=METADATA_TRANSFORM_KEY,
        pairwise_reg_func=registration.phase_correlation_registration,
        new_transform_key="affine_registered",
        groupwise_resolution_method=groupwise_resolution_method,
        pairs=pairs,
    )

    assert len(params) == 6


@pytest.mark.parametrize("transform", ["translation", "rigid"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_linear_two_pass_matches_reference(transform, ndim):
    rng = np.random.default_rng(2)
    noise_params = {
        "normal": {"t_sigma": 0.0, "rot_sigma": 0.0, "scale_sigma": 0.0},
        "outlier": {"t_sigma": 0.0, "rot_sigma": 0.0, "scale_sigma": 0.0},
    }
    grid_shape = (3, 1) if ndim == 2 else (3, 1, 1)
    g_reg, gt_affines = _build_synthetic_graph(
        ndim=ndim,
        grid_shape=grid_shape,
        mode=transform,
        rng=rng,
        noise_params=noise_params,
        outlier_fraction=0.0,
    )

    params_linear, _ = param_resolution.groupwise_resolution(
        g_reg,
        method="linear_two_pass",
        reference_view=0,
        transform=transform,
        # residual_threshold=np.inf,
    )

    # shortest_paths concatenates full affines, so it only matches translation.
    if transform == "translation":
        params_paths, _ = param_resolution.groupwise_resolution(
            g_reg,
            method="shortest_paths",
            reference_view=0,
        )
        for node in g_reg.nodes:
            assert np.allclose(
                params_linear[node].data,
                params_paths[node].data,
                atol=1e-6,
            )


@pytest.mark.parametrize("transform", ["translation", "rigid"])
@pytest.mark.parametrize("grid_size", [5])
@pytest.mark.parametrize("ndim", [2, 3])
def test_linear_two_pass_accuracy_grid(transform, grid_size, ndim):
    rng = np.random.default_rng(3)
    tiles_z = 1 if ndim == 2 else 2
    msims = _make_grid_msims(
        tiles_x=grid_size,
        tiles_y=grid_size,
        tiles_z=tiles_z,
        ndim=ndim,
    )
    g_base = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )
    gt_params, bbox = _build_ground_truth_from_msims(
        msims, transform, rng, rot_sigma=0.01, scale_sigma=0.01
    )
    g_reg = _add_noisy_pairwise_transforms(
        g_base,
        gt_params,
        bbox,
        rng,
        transform,
        trans_sigma_px=0.2,
        rot_sigma=0.01,
        scale_sigma=0.01,
    )

    params, _ = param_resolution.groupwise_resolution(
        g_reg,
        method="linear_two_pass",
        reference_view=0,
        transform=transform,
        # prior_lambda=0,
        # residual_threshold=np.inf,
    )

    t_err, r_err, s_err = _rms_component_errors(params, gt_params)
    # Thresholds scale with dimensionality and the synthetic noise model used
    # above. Translation RMS grows with sqrt(ndim), and the 3D rigid case tends
    # to be a bit noisier due to rotation coupling in the linearized solve, so
    # we allow a slightly higher translation tolerance there.
    t_thresh = 0.5 * np.sqrt(ndim / 2)
    if ndim == 3 and transform == "rigid":
        t_thresh = 0.9
    r_thresh = 0.05 if ndim == 2 else 0.08
    assert t_err < t_thresh
    if transform in ("rigid", "similarity"):
        assert r_err < r_thresh
    if transform == "similarity":
        assert s_err < 0.05


def test_global_optimization_fixes_the_reference_view():
    """The reference view stays fixed whatever the views are labelled.

    The global optimisation relabels a component's views to 0..n-1. With
    the views labelled 1 and 5 the reference 1 has to become index 0; kept
    as 1, it fixes view 5 (index 1) and moves the reference instead.
    """
    stack_props = {
        "shape": {"y": 20, "x": 20},
        "spacing": {"y": 1.0, "x": 1.0},
        "origin": {"y": 0.0, "x": 0.0},
    }
    bbox = xr.DataArray(
        np.array([[0.0, 0.0], [19.0, 19.0]]), dims=["point_index", "dim"]
    )
    shift = np.array([3.0, -2.0])
    affine = np.eye(3)
    affine[:2, 2] = shift
    g_reg = nx.Graph()
    g_reg.add_node(1, stack_props=stack_props)
    g_reg.add_node(5, stack_props=stack_props)
    g_reg.add_edge(
        1,
        5,
        transform=param_utils.affine_to_xaffine(affine),
        quality=0.9,
        overlap=1.0,
        bbox=bbox,
    )
    params, _ = param_resolution.groupwise_resolution(
        g_reg, method="global_optimization", reference_view=1
    )
    reference = np.asarray(params[1]).reshape(-1, 3, 3)[0]
    moved = np.asarray(params[5]).reshape(-1, 3, 3)[0]
    np.testing.assert_allclose(reference, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.abs(moved[:2, 2]), np.abs(shift), atol=1e-6)


@pytest.mark.parametrize(
    "method", ["global_optimization", "shortest_paths", "linear_two_pass"]
)
def test_reference_view_collection_fixes_every_component(method):
    """Many independent pairs in one call: each keeps its own reference fixed.

    Ten pairs (k, k + 10), each its own component, the pair transform a
    translation of the second view. Both views of a pair have the same
    edge-weight sum, so without a reference per component the tie decides,
    and for pairs (6, 16) and (7, 17) it picks the second view. With
    reference_view {0, ..., 9} every first view stays put and every second
    view takes the pair's translation.
    """
    n = 10
    g_reg = nx.Graph()
    shifts = {}
    stack_props = {
        "shape": {"y": 20, "x": 20},
        "spacing": {"y": 1.0, "x": 1.0},
        "origin": {"y": 0.0, "x": 0.0},
    }
    bbox = xr.DataArray(
        np.array([[0.0, 0.0], [19.0, 19.0]]), dims=["point_index", "dim"]
    )
    for k in range(n):
        g_reg.add_node(k, stack_props=stack_props)
        g_reg.add_node(k + n, stack_props=stack_props)
        shift = np.array([3.0 + k, -2.0 * k])
        shifts[k] = shift
        affine = np.eye(3)
        affine[:2, 2] = shift
        g_reg.add_edge(
            k,
            k + n,
            transform=param_utils.affine_to_xaffine(affine),
            quality=0.9 if k % 2 else 0.1,
            overlap=1.0,
            bbox=bbox,
        )
    params, _ = param_resolution.groupwise_resolution(
        g_reg, method=method, reference_view=set(range(n))
    )
    for k in range(n):
        fixed = np.asarray(params[k]).reshape(-1, 3, 3)[0]
        moved = np.asarray(params[k + n]).reshape(-1, 3, 3)[0]
        assert np.allclose(fixed, np.eye(3), atol=1e-6), (method, k, fixed)
        assert np.allclose(
            np.abs(moved[:2, 2]), np.abs(shifts[k]), atol=1e-6
        ), (method, k, moved)


def test_global_optimization_reference_with_noncontiguous_labels():
    """
    The resolved parameter of the reference view must stay identity also
    when node labels are not 0..N-1 in insertion order (they are remapped
    internally, and the reference must be pinned in the remapped space).
    """
    np.random.seed(0)
    msims = _make_sample_msims(tiles_x=3, tiles_y=3)
    g_reg = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )

    bbox = xr.DataArray(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        dims=["point_index", "dim"],
    )
    for e in g_reg.edges:
        g_reg.edges[e]["transform"] = param_utils.affine_to_xaffine(
            param_utils.random_affine(
                ndim=2,
                translation_scale=5,
                rotation_scale=0.01,
                scale_scale=0.02,
            )
        )
        g_reg.edges[e]["quality"] = 1.0
        g_reg.edges[e]["overlap"] = 1.0
        g_reg.edges[e]["bbox"] = bbox

    # shift all labels by one, so that each label is a valid index that
    # points at a different node
    offset = 1
    g_shifted = nx.relabel_nodes(
        g_reg, {n: n + offset for n in g_reg.nodes}, copy=True
    )
    reference_view = offset  # the original node 0

    params, _ = param_resolution.groupwise_resolution(
        g_shifted,
        method="global_optimization",
        reference_view=reference_view,
    )

    np.testing.assert_allclose(
        np.asarray(params[reference_view]).squeeze(),
        np.eye(3),
        atol=1e-6,
    )
