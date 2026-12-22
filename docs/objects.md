# Objects

## Image

Images are represented by `MultiscaleSpatialImage` (msim) objects: [`xarray.DataTree`](https://docs.xarray.dev/en/stable/generated/xarray.DataTree.html)s containing one node per resolution level (`scale0`, `scale1`, ...). Each scale contains

- the pixel data as a data variable named `image`
- at least one _named_ [affine transform parameter](#affine-transformation-parameters) as a further data variable. Its name is the `transform_key`.

A single resolution level is represented by a `SpatialImage` (sim), an [`xarray.DataArray`](https://docs.xarray.dev/en/stable/generated/xarray.DataArray.html) with the transforms attached under `sim.attrs["transforms"]`. See [Defining input data](data_loading_overview.md) for how to create and convert between the two.

Affine transforms are not stored when writing images to OME-Zarr, as they are not supported by versions 0.4 and 0.5 of the format (see [here](https://github.com/ome/ngff/issues/94)).

Example string representation:

`print(msims[0])`
```
<xarray.DataTree>
Group: /
├── Group: /scale0
│       Dimensions:          (t: 1, c: 1, z: 50, y: 512, x: 512, x_in: 4, x_out: 4)
│       Coordinates:
│         * t                (t) int64 8B 0
│         * c                (c) int64 8B 0
│         * z                (z) float64 400B 0.0 2.0 4.0 6.0 ... 92.0 94.0 96.0 98.0
│         * y                (y) float64 4kB 0.0 0.5 1.0 1.5 ... 254.0 254.5 255.0 255.5
│         * x                (x) float64 4kB 0.0 0.5 1.0 1.5 ... 254.0 254.5 255.0 255.5
│         * x_in             (x_in) <U1 16B 'z' 'y' 'x' '1'
│         * x_out            (x_out) <U1 16B 'z' 'y' 'x' '1'
│       Data variables:
│           image            (t, c, z, y, x) uint16 26MB dask.array<chunksize=(1, 1, 50, 256, 256), meta=np.ndarray>
│           affine_metadata  (x_in, x_out) float64 128B 1.0 0.0 0.0 0.0 ... 0.0 0.0 1.0
└── Group: /scale1
        Dimensions:          (t: 1, c: 1, z: 25, y: 256, x: 256, x_in: 4, x_out: 4)
        Coordinates:
          * t                (t) int64 8B 0
          * c                (c) int64 8B 0
          * z                (z) float64 200B 1.0 5.0 9.0 13.0 ... 85.0 89.0 93.0 97.0
          * y                (y) float64 2kB 0.25 1.25 2.25 3.25 ... 253.2 254.2 255.2
          * x                (x) float64 2kB 0.25 1.25 2.25 3.25 ... 253.2 254.2 255.2
          * x_in             (x_in) <U1 16B 'z' 'y' 'x' '1'
          * x_out            (x_out) <U1 16B 'z' 'y' 'x' '1'
        Data variables:
            image            (t, c, z, y, x) uint16 3MB dask.array<chunksize=(1, 1, 25, 256, 256), meta=np.ndarray>
            affine_metadata  (x_in, x_out) float64 128B 1.0 0.0 0.0 0.0 ... 0.0 0.0 1.0
```

## Transformation parameters

### Affine transformation parameters

`xarray.DataArray` containing parameters in the form of

- a homogeneous transform matrix
- of shape (ndim+1, ndim+1)
- datatype `float`

with axis labels

- 't' (optional, one transform per timepoint; present in registration results)
- 'x_in'
- 'x_out'

Example string representation:

`print(msims[0]['scale0/affine_metadata'])`
```
<xarray.DataArray 'affine_metadata' (x_in: 4, x_out: 4)> Size: 128B
array([[1., 0., 0., 0.],
       [0., 1., 0., 0.],
       [0., 0., 1., 0.],
       [0., 0., 0., 1.]])
Coordinates:
  * x_in     (x_in) <U1 16B 'z' 'y' 'x' '1'
  * x_out    (x_out) <U1 16B 'z' 'y' 'x' '1'
```
