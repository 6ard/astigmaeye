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

### Blur that changes with distance

```
pip install -e '.[depth]'
astigmaeye photo.jpg result.png --sphere -0.5 --cylinder -1.5 --axis 20 --pupil 4 --depth estimate --known-distance 800 600 1.5
```

- `--depth estimate` has an AI model, Depth Anything 3, estimate the distance of every pixel. It downloads 670 MB the first time and then runs on your own computer. You can pass a `.npy` file of distances in metres instead.
- `--known-distance` corrects the scale: here, the pixel at column 800, row 600 is 1.5 m away. Use it whenever you can, because the model judges shapes much better than absolute distances.
- `--focus` is the distance the eye looks at. By default it is the centre of the photo.

If the download hangs, set the environment variable `HF_HUB_DISABLE_XET=1` and try again.

### Lights at night

| Drawn street | Sphere -0.50, cylinder -1.00, axis 20, 6 mm pupil |
| --- | --- |
| ![Night street](examples/street.png) | ![The lights are smeared, slanted and surrounded by a glow](examples/street-astigmatism.png) |

```
astigmaeye street.jpg result.png --sphere -0.5 --cylinder -1 --axis 20 --pupil 6 --lights 300 --flaws 3 --age 35
```

- `--lights 300` treats the parts of the photo that are nearly pure white as lights 300 times brighter than that. This is a guess about the scene: white paper can be included, and lamps that look coloured to their core, like some tail lights, are left out. `--darker-photo dark.jpg 6` measures it instead, from a second photo taken from a tripod with 6 stops less exposure.
- `--flaws 3` adds small flaws that a prescription does not list. They shape the rays around lights. Each number is a different made-up eye with a typical amount of them, so try several to find one like yours.
- `--age 35` adds the glow from light scattered inside an eye of that age.

`astigmaeye --help` lists the rest. The defaults assume glasses worn 12 mm from the eye and an eye that can add 8 D of focus.

To see blur of the right size, view the result from the point where it fills the same angle as the original scene: `width / (2 * tan(fov / 2))` away. Wear your glasses, or your own blur is added on top.

## How it works

1. The prescription is moved from the glasses to the cornea.
2. The eye focuses as well as it can for the distance. It can add power but not remove it, so a short-sighted eye cannot focus far away.
3. The remaining error gives a wavefront across the pupil, and Fourier optics turns that into a blur kernel for each colour. Light from the edge of the pupil counts for less (the Stiles-Crawford effect).
4. The kernel is applied to linear light, not to the stored pixel values.

With a distance for each pixel, the photo is split into layers thin enough that blur changes by about a pixel within each. They are blurred separately and painted from far to near, so that near objects blur over what is behind them.

An axis is written as the examiner sees it when facing you, so the simulation mirrors it to get your own view.

## Checks

The tests compare the results with:

- the method of a [2016 study](https://www.inf.ufrgs.br/%7Eoliveira/pubs_files/PersVisSim/Vision_Simulation_SIBGRAPI_2016.pdf), written separately from its formulas. The kernels differ by about 1% of the light or less for five prescriptions. The study's own photo comparison has not been repeated.
- the exact diffraction limit of a perfect eye
- the blur size that ray optics predicts
- the clock-dial rule that opticians use to find the axis
- ray tracing of a near object in front of a far scene. The average difference is about 0.3% of full brightness, and the largest, at the object's edge, is 9%.
- the CIE glare function: all its light adds up to 1 within 7%, and it agrees with the CIE's simplified equation within 26% from 1 to 30 degrees
- the average amount of flaws measured in 2560 eyes, 0.33 microns for a 6 mm pupil

The distance estimates were compared with measured distances in 13 photos (6 NYU Depth V2, 6 DIODE, 1 Middlebury). The overall scale was off by up to 16% in the NYU photos, by 22-46% in five of the DIODE photos and by 40% in the Middlebury one. One outdoor photo failed completely. With the scale corrected, distances were off by 5-15% on average in ten of the 12 NYU and DIODE photos, but by much more in two outdoor ones.

## Limits

- A photo does not show what is behind an object, so the blur at its edges uses a guess.
- The flaws from `--flaws` are typical, not yours. Only an eye test with an aberrometer can measure yours.
- The fine needles of light that many people see around a lamp come partly from tiny particles in the eye, which are not simulated.
- A screen cannot show a lamp at its real brightness, so its surroundings look right but the lamp itself does not dazzle.
- The blur is exact at the centre of the photo and slightly off towards the edges of wide-angle photos.

## Development

```
pip install -e '.[dev]'
pytest
ruff check .
```
