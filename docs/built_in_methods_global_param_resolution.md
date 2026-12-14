# Global parameter resolution

After pairwise registration, global parameter resolution computes a consistent
transform for each view. Select a built-in method by name via
`registration.register(..., groupwise_resolution_method=...)` and pass options
through `groupwise_resolution_kwargs`. Custom methods are described in the
Extension API section.

## `global_optimization` (default)

- Iterative optimization on a virtual-bead graph derived from pairwise overlaps.
- Supports `transform` modes: translation, rigid, similarity, affine.
- Prunes edges based on residuals to reject outliers.
- Robust but can be slower for large graphs.

### The `transform` option

The `global_optimization` method accepts a `transform` setting in
`groupwise_resolution_kwargs` that constrains the type of transforms computed
during global parameter resolution. It defaults to `"translation"`, which means
final transformations are limited to translations. If your pairwise
registration method returns higher-order transforms (e.g. rigid, similarity, or
affine), you need to set `transform` explicitly to preserve those components:

```python
groupwise_resolution_kwargs={
    "transform": "rigid",  # constrains the final type of transforms returned for each tile
}
```

For example, when using `registration_ITKElastix` with
`transform_types=["Rigid", "Affine"]`, it typically makes sense to set `"transform": "affine"` so that the global resolution step retains the full affine transforms rather than discarding
everything beyond translation.


## `linear_two_pass` (experimental)

- Sparse Laplacian-style solves with first-order rotation linearization
  and two-pass outlier pruning.
- Supports `transform` modes: translation, rigid.
- Key options: `residual_threshold` or `mad_k`, `keep_mst`, `weight_mode`,
  and `prior_lambda` (stage-frame regularizer).
- Uses physical residuals for pruning; designed for fast global correction.

## `shortest_paths`

- Builds global transforms by concatenating pairwise transforms along
  quality-weighted shortest paths.
- Very fast and deterministic.
- Best when the registration graph is tree-like or pairwise registrations are
  reliable; drift can accumulate in loopy graphs.

## The `reference_view` option

All built-in methods accept `reference_view` in `groupwise_resolution_kwargs`:
the view that stays fixed, i.e. keeps the transform it has in `transform_key`.
All other views are placed relative to it. Without it, the method chooses a
reference itself.

Views that are not connected by any registered pair form separate groups
(connected components), which are resolved independently. Each group needs its
own reference, so `reference_view` can also be a collection of views, one per
group. A group that contains none of them chooses its reference itself; more
than one in the same group is an error.

### Example: registering imaging cycles tile by tile

In multi-cycle imaging, every tile of a later cycle is registered to the same
tile of the first cycle. Passing these pairs explicitly gives one group per
tile, all registered in a single `register` call:

```python
from multiview_stitcher import registration

# msims_cycle1[k] and msims_cycle2[k] show the same tile
n_tiles = len(msims_cycle1)
msims = msims_cycle1 + msims_cycle2

params = registration.register(
    msims,
    transform_key="stage_metadata",
    new_transform_key="registered_to_cycle1",
    reg_channel="DAPI",
    # tile k of cycle 2 against tile k of cycle 1
    pairs=[(k, n_tiles + k) for k in range(n_tiles)],
    pre_registration_pruning_method=None,
    # the cycle 1 tile stays fixed in every pair
    groupwise_resolution_kwargs={"reference_view": set(range(n_tiles))},
)
```

The cycle 1 tiles keep their positions and each cycle 2 tile receives the
correction that aligns it with its cycle 1 tile. With a single
`reference_view`, only the pair containing it would be guaranteed to keep its
cycle 1 tile fixed: in the other pairs either tile could be the one that
moves.
