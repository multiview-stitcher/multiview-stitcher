import dask
import numpy as np
import pytest
from dask import compute, delayed

from multiview_stitcher import (
    io,
    msi_utils,
    mv_graph,
    param_utils,
    sample_data,
    spatial_image_utils,
)
from multiview_stitcher.io import METADATA_TRANSFORM_KEY


@pytest.mark.parametrize(
    "ndim, overlap",
    [(ndim, overlap) for ndim in [2, 3] for overlap in [0, 1, 3]],
)
def test_overlap(ndim, overlap):
    spacing_x = 0.5
    spacing_y = 0.5
    spacing_z = 2
    sims = sample_data.generate_tiled_dataset(
        ndim=ndim,
        overlap=overlap,
        N_c=2,
        N_t=1,
        tile_size=15,
        tiles_x=3,
        tiles_y=2,
        tiles_z=2,
        spacing_x=spacing_x,
        spacing_y=spacing_y,
        spacing_z=spacing_z,
    )

    sims = [sim.sel(t=0) for sim in sims]

    stack_propss = [
        spatial_image_utils.get_stack_properties_from_sim(
            sim, transform_key=METADATA_TRANSFORM_KEY
        )
        for sim in sims
    ]

    overlap_results = []
    for isim1, _sim1 in enumerate(sims):
        for isim2, _sim2 in enumerate(sims):
            overlap_results.append(
                delayed(mv_graph.get_overlap_between_pair_of_stack_props)(
                    stack_propss[isim1],
                    stack_propss[isim2],
                )
            )

    overlap_areas = [
        overlap_result[0]
        for overlap_result in compute(overlap_results, scheduler="processes")[
            0
        ]
    ]

    overlap_areas = np.array(overlap_areas).reshape((len(sims), len(sims)))

    unique_overlap_areas = np.unique(overlap_areas)

    # remove duplicate values (because of float comparison)
    unique_overlap_areas_filtered = list(unique_overlap_areas.copy())

    for uoa in unique_overlap_areas:
        if (
            len(
                np.where(
                    np.abs(uoa - np.array(unique_overlap_areas_filtered))
                    < spacing_x / 10.0
                )[0]
            )
            > 1
        ):
            unique_overlap_areas_filtered.remove(uoa)

    unique_overlap_areas_filtered = np.array(unique_overlap_areas_filtered)

    if overlap == 0:
        assert len(unique_overlap_areas_filtered) == 1 + 1
        assert overlap_areas[0][1] == -1

    else:
        if ndim == 2:
            if overlap == 1:
                assert len(unique_overlap_areas_filtered) == 2
            else:
                assert len(unique_overlap_areas_filtered) == 4
        elif ndim == 3:
            if overlap == 1:
                assert len(unique_overlap_areas_filtered) == 2
            else:
                assert len(unique_overlap_areas_filtered) == 5

        assert np.min(overlap_areas) == -1
        assert np.max(overlap_areas) > 0

    return


def test_mv_graph_creation():
    sims = io.read_mosaic_into_sims(sample_data.get_mosaic_sample_data_path())

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    view_adj_graph = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )

    assert len(view_adj_graph.nodes) == len(sims)
    assert len(view_adj_graph.edges) == 1

    return


@pytest.mark.parametrize(
    "ndim",
    [2, 3],
)
def test_points_inside_sim(ndim):
    sim = sample_data.generate_tiled_dataset(
        ndim=ndim,
        overlap=0,
        N_c=1,
        N_t=1,
        tile_size=5,
        tiles_x=1,
        tiles_y=1,
        tiles_z=1,
    )[0]

    sdims = spatial_image_utils.get_spatial_dims_from_sim(sim)

    stack_props = spatial_image_utils.get_stack_properties_from_sim(
        sim, transform_key=METADATA_TRANSFORM_KEY
    )

    center = mv_graph.get_center_from_stack_props(stack_props)
    below_origin = np.array(
        [
            stack_props["origin"][dim] - stack_props["spacing"][dim]
            for dim in sdims
        ]
    )

    pts = np.array([center, below_origin])

    assert np.array_equal(
        mv_graph.points_inside_sim(
            pts, sim, transform_key=METADATA_TRANSFORM_KEY
        ),
        [True, False],
    )


def test_get_vertices_from_stack_props():
    sim = sample_data.generate_tiled_dataset(
        ndim=2,
        overlap=0,
        N_c=1,
        N_t=1,
        tile_size=5,
        tiles_x=1,
        tiles_y=1,
    )[0]

    spatial_image_utils.set_sim_affine(
        sim,
        param_utils.identity_transform(2, t_coords=[0]),
        transform_key="affine_t",
    )

    stack_props = spatial_image_utils.get_stack_properties_from_sim(
        sim, transform_key="affine_t"
    )

    vertices = mv_graph.get_vertices_from_stack_props(stack_props)

    assert vertices.shape == (4, 2)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_prune_view_adjacency_graph():
    # create random distribution of sims
    size = 10
    N = 10

    np.random.seed(0)
    positions = np.random.random((N, 2)) * N * size / 2 - size * N / 2
    sdims = ["y", "x"]
    sims = [
        spatial_image_utils.get_sim_from_array(
            np.zeros([size] * 2, dtype=np.uint8),
            dims=sdims,
            translation=dict(zip(sdims, positions[iview])),
            transform_key=METADATA_TRANSFORM_KEY,
        )
        for iview in range(N)
    ]

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    g = mv_graph.build_view_adjacency_graph_from_msims(
        msims,
        transform_key=METADATA_TRANSFORM_KEY,
    )

    for pre_registration_pruning_method in [
        "shortest_paths_overlap_weighted",
        "otsu_threshold_on_overlap",
        "keep_axis_aligned",
    ]:
        g_reg = mv_graph.prune_view_adjacency_graph(
            g,
            method=pre_registration_pruning_method,
        )

        assert len(g_reg.nodes) == N


@pytest.mark.parametrize("ndim", [2, 3])
def test_overlap_of_axis_aligned_boxes_without_linear_program(ndim, monkeypatch):
    """
    The overlap of two axis-aligned views is found from their corners and
    equals the general path's result (which finds an interior point with a
    linear program). Rotated and touching views take the general path.
    """
    sdims = ["z", "y", "x"][-ndim:]

    def get_stack_props(origin, angle=0.0):
        affine = np.eye(ndim + 1)
        affine[-3:-1, -3:-1] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        return {
            "shape": {dim: 11 for dim in sdims},
            "spacing": {dim: 0.5 for dim in sdims},
            "origin": dict(zip(sdims, origin)),
            "transform": param_utils.affine_to_xaffine(affine),
        }

    n_linprog = []
    linprog = mv_graph.linprog

    def counting_linprog(*args, **kwargs):
        n_linprog.append(1)
        return linprog(*args, **kwargs)

    monkeypatch.setattr(mv_graph, "linprog", counting_linprog)

    def get_overlap(sp1, sp2, general_path=False):
        n_linprog.clear()
        if general_path:
            with monkeypatch.context() as m:
                m.setattr(
                    mv_graph,
                    "_get_axis_aligned_box_from_stack_props",
                    lambda stack_props: None,
                )
                return mv_graph.get_overlap_between_pair_of_stack_props(
                    sp1, sp2
                )
        return mv_graph.get_overlap_between_pair_of_stack_props(sp1, sp2)

    sp = get_stack_props([0.0] * ndim)

    # overlapping: a box with sides 5 - 1.3, 5 - 0.7 (and 5)
    sp_overlapping = get_stack_props(([0.0] if ndim == 3 else []) + [1.3, 0.7])
    volume, intersection = get_overlap(sp, sp_overlapping)
    assert not n_linprog
    assert np.isclose(volume, 3.7 * 4.3 * (5 if ndim == 3 else 1))
    volume_general, intersection_general = get_overlap(
        sp, sp_overlapping, general_path=True
    )
    assert n_linprog
    assert np.isclose(volume, volume_general, rtol=1e-12)
    # the same vertices; their order depends on the interior point and on
    # the platform

    def sorted_vertices(intersection):
        vertices = intersection.intersections
        return vertices[np.lexsort(np.round(vertices, 9).T)]

    np.testing.assert_allclose(
        sorted_vertices(intersection),
        sorted_vertices(intersection_general),
        atol=1e-12,
    )

    # not overlapping
    sp_apart = get_stack_props(([0.0] if ndim == 3 else []) + [6.0, 0.7])
    assert get_overlap(sp, sp_apart) == (-1, None)
    assert not n_linprog
    assert get_overlap(sp, sp_apart, general_path=True) == (-1, None)

    # touching, and rotated views: the general path, as before
    sp_touching = get_stack_props(([0.0] if ndim == 3 else []) + [5.0, 0.7])
    get_overlap(sp, sp_touching)
    assert n_linprog
    sp_rotated = get_stack_props(
        ([0.0] if ndim == 3 else []) + [1.3, 0.7], angle=0.2
    )
    volume, intersection = get_overlap(sp, sp_rotated)
    assert n_linprog
    assert volume > 0


@pytest.mark.parametrize("rotated", [False, True])
def test_view_adjacency_graph_computes_each_pair_once(rotated, monkeypatch):
    """
    Neighbouring views are found in both directions, but the overlap of each
    pair is computed once. The graph equals the one obtained by computing
    both directions, as was done before (the edge kept the value of the
    second direction, which for rotated views can differ in the last digits).
    """
    sims = sample_data.generate_tiled_dataset(
        ndim=2, N_t=1, N_c=1, tile_size=20, tiles_x=3, tiles_y=3, overlap=4
    )
    if rotated:
        for isim, sim in enumerate(sims):
            angle = 0.01 * (isim - 4)
            affine = np.eye(3)
            affine[:2, :2] = [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ]
            spatial_image_utils.set_sim_affine(
                sim,
                param_utils.affine_to_xaffine(affine),
                transform_key=METADATA_TRANSFORM_KEY,
                base_transform_key=METADATA_TRANSFORM_KEY,
            )
    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    calls = []
    get_overlap = mv_graph.get_overlap_between_pair_of_stack_props

    def counting_get_overlap(*args, **kwargs):
        calls.append(1)
        return get_overlap(*args, **kwargs)

    monkeypatch.setattr(
        mv_graph,
        "get_overlap_between_pair_of_stack_props",
        counting_get_overlap,
    )

    with dask.config.set(scheduler="synchronous"):
        g = mv_graph.build_view_adjacency_graph_from_msims(
            msims, transform_key=METADATA_TRANSFORM_KEY
        )
        n_calls = len(calls)

        # both directions of every pair, the second one last
        n_views = len(msims)
        both_directions = [
            (i, j) for i in range(n_views) for j in range(n_views) if i != j
        ]
        g_both = mv_graph.build_view_adjacency_graph_from_msims(
            msims, transform_key=METADATA_TRANSFORM_KEY, pairs=both_directions
        )

    # 12 direct neighbours and 8 diagonal ones in a 3x3 grid
    assert len(g.edges) == 20
    assert n_calls <= n_views * (n_views - 1) // 2

    assert set(g.edges) == set(g_both.edges)
    for view1, view2, overlap in g.edges(data="overlap"):
        assert overlap == g_both.edges[view1, view2]["overlap"]


def test_view_adjacency_graph_overlaps_in_process_or_with_dask(monkeypatch):
    """
    Up to get_overlaps_in_process_max_pairs() pairs the overlaps are computed
    in the calling process, above that with dask. Both give the same graph.
    By default there is no limit.
    """
    sims = sample_data.generate_tiled_dataset(
        ndim=2, N_t=1, N_c=1, tile_size=20, tiles_x=3, tiles_y=3, overlap=4
    )
    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    with_dask = []
    compute_overlaps_with_dask = mv_graph._compute_overlaps_with_dask

    def recording_compute_overlaps_with_dask(stack_props_pairs):
        with_dask.append(len(stack_props_pairs))
        return compute_overlaps_with_dask(stack_props_pairs)

    monkeypatch.setattr(
        mv_graph,
        "_compute_overlaps_with_dask",
        recording_compute_overlaps_with_dask,
    )

    assert mv_graph.get_overlaps_in_process_max_pairs() is None

    graphs = {}
    for max_pairs in [None, 20, 19]:
        monkeypatch.setattr(
            mv_graph, "OVERLAPS_IN_PROCESS_MAX_PAIRS", max_pairs
        )
        graphs[max_pairs] = mv_graph.build_view_adjacency_graph_from_msims(
            msims, transform_key=METADATA_TRANSFORM_KEY
        )

    # the 3x3 grid has 20 pairs of neighbours: only the limit of 19 uses dask
    assert with_dask == [20]
    for max_pairs in [None, 20]:
        assert list(graphs[max_pairs].edges(data="overlap")) == list(
            graphs[19].edges(data="overlap")
        )
    assert len(graphs[20].edges) == 20
