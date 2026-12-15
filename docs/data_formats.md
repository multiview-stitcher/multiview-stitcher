# Data formats

!!! note
    `multiview-stitcher` works with any numpy-like input arrays. Therefore, as long as the data can be read into a numpy array, it can be used with `multiview-stitcher`.

For attaching metadata to arrays, multiview-stitcher works with `SpatialImage` objects: [`xarray.DataArray`](https://docs.xarray.dev/en/stable/generated/xarray.DataArray.html)s with spatial coordinates and additional transform matrices attached. They can be constructed from Numpy, Dask or CuPy arrays as such:

```python
from multiview_stitcher import spatial_image_utils as si_utils
sim = si_utils.get_sim_from_array(
    tile_array,
    dims=["c", "y", "x"],
    scale={'y': 0.5, 'x': 0.5},
    translation={"y": 30, "x": 50},
    transform_key="stage_metadata",
    c_coords=['DAPI', 'GFP'],
)
```

A multiscale version of this object is represented by `MultiscaleSpatialImage` objects ([`xarray.DataTree`](https://docs.xarray.dev/en/stable/generated/xarray.DataTree.html)s with one node per resolution level), which can be created as such:

```python
from multiview_stitcher import msi_utils
msim = msi_utils.get_msim_from_sim(sim, scale_factors=[2, 4])
```

The following code can be used to extract a given scale from a multiscale image:

```python
sim = msi_utils.get_sim_from_msim(msim, scale="scale0")
```


## OME-Zarr

!!! note
    `multiview-stitcher` reads and writes OME-Zarr (NGFF) versions 0.4 and 0.5. These versions support scale and translation, but not affine transformations, which therefore are not stored in the OME-Zarr files.

`multiview_stitcher.ngff_utils` provides convenience functions for reading and writing OME-Zarrs (`read_msim_from_ome_zarr`, `read_sim_from_ome_zarr` and `write_sim_to_ome_zarr`) using [`ngff-zarr`](https://github.com/thewtex/ngff-zarr).


## Built-in readers for further file formats

| Format | Function | Returns |
|--------|----------|---------|
| CZI, mosaic | `io.read_mosaic_into_sims` | One `SpatialImage` per tile |
| CZI, multi-view light-sheet | `czi_utils.read_multiview_czi_into_sims` | One `SpatialImage` per view |
| TIFF | `io.read_tif_into_msim` | `MultiscaleSpatialImage` |
| Imaris (`.ims`) | `imaris_utils.read_imaris_into_msim` | `MultiscaleSpatialImage` |

Reading CZI and Imaris files requires [optional dependencies](installation.md#optional-dependencies).

## Further file formats

[`bioio`](https://github.com/bioio-devs/bioio) is a very convenient library for reading a large variety of image files and it includes support for lazy loading. Here's example code of how to use `bioio` to load an image file into a tile compatible with `multiview-stitcher`:

```python
from bioio import BioImage
from multiview_stitcher import spatial_image_utils as si_utils

# use bioio to load the image as a xarray.DataArray
bioio_xr = BioImage("my_file.tiff").get_xarray_dask_stack().squeeze()

# ensure that dimension names are lowercase (expected by the get_sim_from_array function)
bioio_xr = bioio_xr.rename(
    {dim: dim.lower() for dim in bioio_xr.dims}
    )

sim = si_utils.get_sim_from_array(
    bioio_xr.data,
    dims=bioio_xr.dims,
    scale=si_utils.get_spacing_from_sim(bioio_xr),      # dict of voxel sizes for each dim
    translation=si_utils.get_origin_from_sim(bioio_xr), # dict of origin coordinates for each dim
    c_coords=bioio_xr.coords["c"].values,
    transform_key="stage_metadata",
)
```