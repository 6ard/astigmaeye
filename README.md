# AstigmaEye

AstigmaEye takes a photo and a glasses prescription, and shows how the scene would look to that eye without its glasses. It computes the blur from the physics of the eye instead of using a generic blur filter.

| Original | Cylinder -1.50, axis 20, 4 mm pupil |
| --- | --- |
| ![Test chart](examples/chart.png) | ![The chart with only the lines near 1 o'clock still sharp](examples/chart-astigmatism.png) |

## Use

```
pip install -e .
astigmaeye photo.jpg result.png --sphere -0.5 --cylinder -1.5 --axis 20 --pupil 4 --distance 5
```

- `--sphere`, `--cylinder` and `--axis` are SPH, CYL and AXIS for one eye, as written on the prescription.
- `--pupil` is the pupil diameter in mm. It changes the blur as much as the prescription does. Rough values are 2-3 in sunlight, 3-5 indoors and 5-8 at night.
- `--distance` is the distance to the scene in metres. Leave it out for far away.
- `--fov` is the photo's horizontal field of view in degrees. Most phone photos record it, but it is wrong if the photo was cropped.

`astigmaeye --help` lists the rest. The defaults assume glasses worn 12 mm from the eye and an eye that can add 8 D of focus.

To see blur of the right size, view the result from the point where it fills the same angle as the original scene: `width / (2 * tan(fov / 2))` away. Wear your glasses, or your own blur is added on top.

## How it works

1. The prescription is moved from the glasses to the cornea.
2. The eye focuses as well as it can for the distance. It can add power but not remove it, so a short-sighted eye cannot focus far away.
3. The remaining error gives a wavefront across the pupil, and Fourier optics turns that into a blur kernel for each colour. Light from the edge of the pupil counts for less (the Stiles-Crawford effect).
4. The kernel is applied to linear light, not to the stored pixel values.

An axis is written as the examiner sees it when facing you, so the simulation mirrors it to get your own view.

## Checks

The tests compare the results with:

- the method of a [2016 study](https://www.inf.ufrgs.br/%7Eoliveira/pubs_files/PersVisSim/Vision_Simulation_SIBGRAPI_2016.pdf), written separately from its formulas. The kernels differ by less than 1% of the light for five prescriptions. The study's own photo comparison has not been repeated.
- the exact diffraction limit of a perfect eye
- the blur size that ray optics predicts
- the clock-dial rule that opticians use to find the axis

## Limits

- The whole photo is treated as being at one distance.
- Only errors listed on a prescription are included. Other flaws of the eye, which matter most with a wide pupil at night, are not.
- Bright lights are clipped in ordinary photos, so their streaks come out too dim.
- The blur is exact at the centre of the photo and slightly off towards the edges of wide-angle photos.

## Development

```
pip install -e '.[dev]'
pytest
ruff check .
```
