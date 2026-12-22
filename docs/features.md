# Features

Below is a list of features which are either already implemented or are on the roadmap.

## Dimensionality
- [x] 2D
- [x] 3D

## Registration

### Pairwise registration methods
- [x] Phase correlation
- [x] ANTsPy
- [x] ITKElastix (`itk-elastix`, or `itkwasm-elastix` in the browser)
- [x] Bead alignment
- [ ] Phase correlation for rotation + translation

### Global parameter resolution

- [x] Graph construction
- [x] Automatic determination of reference view
- [x] Parameter concatenation along graph connectivity paths
- [x] Global optimization of registration parameters from (potentially overdetermined) pairwise transforms
- [x] Fast linear resolution for translation and rigid transforms (experimental)

### Further registration features

- [x] Stabilization of timelapses
- [x] Image similarity metrics for comparing registration results

## Transformations

- [x] Chunked `dask_image.ndinterp.affine_transform`
- [x] Cupy-based transform
- [ ] Chaining transformations instead of working with static coordinate systems

## Fusion

### General

- [x] Modular API to plug in different fusion and weight functions
- [ ] Support for fusion label maps
- [x] GPU-accelerated fusion via `backend="cupy"`

### Supported fusion methods:

  - [x] Weighted average
  - [x] Simple average
  - [x] Maximum intensity projection
  - [x] First view (no blending)
  - [x] Multi-view deconvolution

### Supported weights:

  - [x] Linear blending
  - [x] Content-based

## Supported data formats

- [x] OME-Zarr
- [x] Zarr based intermediate file format for reading and writing multiscale images including their affine transforms (serialized `xarray.DataTree`), compatible with parallel dask workflows
- CZI input
  - [x] Multi-positioning
  - [x] Light-sheet (multi-view)
- [x] Imaris input
- [x] TIF input
- [x] TIF writing

## Visualization

### Neuroglancer

See [Neuroglancer](neuroglancer.md).

- [x] Web-based visualization of images together with their affine transforms, no installation required

### Napari

See [napari-stitcher](https://github.com/multiview-stitcher/napari-stitcher).

- [x] 2D slice view: multiscale rendering
- 3D rendered view:
  - [x] Lowest scale
  - [ ] Chunked rendering
- [x] Colormaps optimized for highlighting differences between overlapping views

## Supported usage modes
- [x] As a library to build custom reconstruction workflows
- [x] Napari plugin
- [x] [Browser app](stitching_in_the_browser.md), no installation required
- [x] Convenience function for processing on HPC
