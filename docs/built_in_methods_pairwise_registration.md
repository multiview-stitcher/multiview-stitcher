# Pairwise registration

Multiview-stitcher ships with built-in pairwise registration functions that can
be selected in `registration.register` via `pairwise_reg_func`. For custom
implementations, see the Extension API section.

## `phase_correlation_registration` (default)

- Pixel-space, translation-only registration based on
  `skimage.registration.phase_cross_correlation`.
- Handles NaNs in the overlap; automatically chooses union/intersection
  disambiguation based on valid pixels.
- Sub-pixel refinement is enabled via `upsample_factor` (defaults to 10 in 2D,
  2 in 3D).
- Fast and robust for translational overlaps.

## `registration_marker_based`

- Registration based on fiducial beads (or other point-like markers) instead of
  image intensities. Markers are matched between views using local geometric
  descriptors, followed by RANSAC and, optionally, ICP refinement (`icp=True`).
- Supports `transform_type`: `"translation"`, `"rigid"` (default), `"affine"`.
- Affines are kept close to rigid where the matches do not determine them (few,
  wrong or nearly coplanar matches), so that they cannot collapse.
  `affine_prior_std` (default 0.1) is the expected deviation of the linear part
  from a rotation; lower it to stay closer to rigid. Use `None` to fit
  unconstrained affines, e.g. if views differ by scales or shears well above 10%.
- Only point coordinates are compared, so no image data is loaded.
- Requires a point set attached to each view. `register` reads it from
  `points_key` (default `"beads"`).

```python
from multiview_stitcher import detection, msi_utils, registration

# detect beads in each view and attach them under "beads"
for msim in msims:
    beads = detection.detect_beads(
        msi_utils.multiscale_sel_coords(msim, {"c": "beads_channel"}),
        detection_func_kwargs={
            "target_size_physical": 2.0,  # approximate bead diameter
        },
    )
    msi_utils.set_point_set(msim, beads, points_key="beads")

registration.register(
    msims,
    reg_channel="beads_channel",
    transform_key="stage_metadata",
    new_transform_key="bead_registered",
    points_key="beads",
    pairwise_reg_func=registration.registration_marker_based,
    pairwise_reg_func_kwargs={
        "transform_type": "rigid",
        "ransac_max_error": 5.0,  # maximum residual of a match, in physical units
    },
    groupwise_resolution_kwargs={"transform": "rigid"},
)
```

`detect_beads` localises points with sub-voxel precision, using the same
iterative quadratic fit as BigStitcher (`subvoxel=True`, the default). Custom
detection functions can support this by accepting `return_response` and returning
`(labels, response)`.

### Dense points and thin overlaps

By default, points are matched by their local geometric descriptors only, so the
initial alignment does not matter. This suits isolated beads, but is ambiguous
for dense point sets, such as blobs detected in tissue, in particular if the
overlaps are thin. If the views are already approximately aligned, set
`search_radius` to match points only within this distance of the position
predicted by `transform_key`:

```python
pairwise_reg_func_kwargs={
    "transform_type": "rigid",
    "search_radius": 5.0,  # largest expected misalignment, in physical units
    "ransac_max_error": 1.0,  # well below the distance between points
    "icp": True,  # refine using all points, not only those with matching descriptors
},
```

- `search_radius` works for tiles and for rotated views, as points are compared
  after applying the initial transforms. It needs to cover the misalignment
  within the overlap, including the effect of rotations. Smaller values yield
  more correspondences.
- Keep `ransac_max_error` several times smaller than `search_radius`. Otherwise
  wrong matches can pass as inliers; a warning is shown in this case.
- `prefilter_markers=True` in `register` ignores points outside of the overlap,
  which saves time. The overlap is the one predicted by the initial transforms,
  so matching points close to its border can be lost. To keep them, also set
  `overlap_tolerance` to at least `search_radius`, which extends the overlap.
- `overlap_tolerance` does not replace `search_radius`: it determines which
  points are considered, while `search_radius` determines which of them can be
  matched to each other. Note that `overlap_tolerance` can also add pairs of
  views to register, as it applies to finding overlapping views, too.
- If too few correspondences are found, the error message states at which step
  they were lost and which parameters to change.

See the [multi-view reconstruction notebook](https://github.com/multiview-stitcher/multiview-stitcher/blob/main/notebooks/multiview_reconstruction.ipynb)
for a full example, including how to tune and check the bead detection.

## `registration_ANTsPy`

- Physical-space registration using ANTsPy (requires the optional `antspyx`
  dependency).
- Runs a sequence of transform stages (default: Translation, Rigid,
  Similarity) starting from the passed `initial_affine`.
- Respects image spacing and origin; useful when simple translation is not
  sufficient.
- Configure via `pairwise_reg_func_kwargs`, e.g. `transform_types`,
  `aff_metric`, or `aff_iterations`.

## `registration_ITKElastix`

- Physical-space registration using ITKElastix (requires the optional
  `itk-elastix` dependency: `pip install multiview-stitcher[itk-elastix]`, or
  `itkwasm-elastix` &mdash; see `backend` under [Options](#options)).
- Runs a sequence of transform stages (default: Translation, Rigid) starting from the passed `initial_affine`. Supported stages: `'Translation'`, `'Rigid'`, `'Similarity'`, `'Affine'` (case-insensitive).
- Respects image spacing and origin; each stage threads its result forward as the initial transform for the next stage.
- Configure via `pairwise_reg_func_kwargs`, for example:

```python
registration.register(
    msims,
    pairwise_reg_func=registration.registration_ITKElastix,
    pairwise_reg_func_kwargs={
        "transform_types": ["Rigid", "Affine"],
        "number_of_resolutions": 3,
        "number_of_iterations": 500,
        "metric": "AdvancedMattesMutualInformation",
    },
    groupwise_resolution_kwargs={
        "transform": "Affine",  # this typically equals the last transform type in pairwise_reg_func_kwargs
    },
)
```

### Options

| Keyword | Type | Default | Description |
|---------|------|---------|-------------|
| `transform_types` | list of str | `["Translation", "Rigid"]` | Sequence of transform stages to run. Each stage feeds its result as the initial transform for the next. Supported values: `"Translation"`, `"Rigid"`, `"Similarity"`, `"Affine"` (case-insensitive). |
| `number_of_resolutions` | int | `2` | Number of resolution levels in the multi-resolution pyramid. Higher values let the optimizer start from coarser scales, improving convergence on large shifts. |
| `number_of_iterations` | int | elastix default | Maximum optimizer iterations per resolution level. If not set, the elastix default for the chosen transform type is used. |
| `metric` | str | elastix default | Similarity metric. Common choices: `"AdvancedMattesMutualInformation"` (good for multi-modal), `"AdvancedNormalizedCorrelation"`, `"AdvancedMeanSquares"`, `"NormalizedMutualInformation"`. |
| `log_to_console` | bool | `False` | Print elastix logging output to the console (useful for debugging). Only the `itk` backend takes it. |
| `backend` | str | auto | Which elastix to run: `"itk"` (the `itk-elastix` package) or `"itkwasm"` (the WebAssembly build). By default `itk-elastix` where it is installed, and the WebAssembly build otherwise. |

Any additional keyword arguments are forwarded to the backend's registration
call, i.e. to `itk.elastix_registration_method` for the `itk` backend.
