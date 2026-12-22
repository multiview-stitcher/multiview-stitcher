# Accuracy

Here are some things to do if you encounter issues with the accuracy of the registration.

## Determining which pairs of tiles/views are registered

Do you have a regular grid of input tiles? In that case it's recommended to use `register(..., pre_registration_pruning_method="keep_axis_aligned")` (available in multiview-stitcher >=0.1.18), which disregards diagonal overlaps during pairwise registration.

```python
register(
  ...,
  pre_registration_pruning_method="keep_axis_aligned",
  )
```

## Registration binning

1. Decrease the registration binning, with {'z': 1, 'y': 1, 'x': 1} performing the registration on the highest possible resolution.

!!! note "Binning"
    Keep in mind that typically not much is gained from binning factors lower than 2.

## Choosing the right method for pairwise registration

### Type of transform

Consider which transform suits your data best:
1. Translation
1. Rigid
1. Similarity
1. Affine

### Available registration implementations:
1. Phase correlation (translation)
1. AntsPy (translation, rigid, similarity, affine)
1. ITK-elastix (translation, rigid, similarity, affine) - prefered for more-than-translation registration
1. [Bead-based registration](built_in_methods_pairwise_registration.md#registration_marker_based) (translation, rigid, affine) - for samples containing fiducial beads
1. [Custom registration functions](extension_api_pairwise_registration.md) (up to affine)

## Change the parameters used during global parameter resolution

### Type of transform

Following pairwise registration, determining the global transformation parameters can also be done assuming different types of transforms:
  1. Translation
  1. Rigid
  1. Similarity
  1. Affine

Example:
```python
registration.register(
  ...
  groupwise_resolution_kwargs={
      'transform': 'translation', # 'rigid', 'similarity', 'affine'
  }
)
```

### Alternative methods for global parameter resolution

`shortest_paths` concatenates the pairwise transforms, without optimizing them globally. `linear_two_pass` (experimental) is a fast global method for translations and rigid transforms. See [Global parameter resolution](built_in_methods_global_param_resolution.md) for details.

```python
registration.register(
  ...
  groupwise_resolution_method='shortest_paths',
  groupwise_resolution_kwargs={
      'reference_view': 0, # optional, index of the view to keep fixed
  }
)
```

```python
registration.register(
  ...
  groupwise_resolution_method='linear_two_pass',
  groupwise_resolution_kwargs={
      'transform': 'rigid', # 'translation'
  }
)
```
