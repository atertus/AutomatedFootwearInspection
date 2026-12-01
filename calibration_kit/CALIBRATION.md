# Calibrating the shoe rig

Calibration teaches the program two things about every camera:

1. **Its lens**: how the picture bends towards the edges (strong on the two fisheye cameras under the glass).
2. **Where it sits**: how a point on the glass maps to a pixel, so sizes can be measured in millimetres.

It takes about 30–45 minutes and only has to be redone if a camera is moved, refocused or zoomed.

## What you need

- `checkerboard_A4_25mm.pdf` from this folder, printed on A4 **at 100% / "Actual size"** (not "Fit to page").
- A stiff, flat backing (foam board or thick card) and glue or tape.
- A tape measure and some masking tape.
- The normal capture software (each press saves the 5 photos + .json files).

## Step 0: lock the cameras

- Turn **autofocus off** and fix focus and zoom on every camera (the `cam0` lens is an autofocus lens; its focus value is in each capture's .json).
- Use the lighting you will scan with.
- After this, don't touch the cameras. If one moves, redo that camera.

## Step 1: print and check the board

1. Print the PDF and measure the black scale bar under the board: it must be **exactly 100 mm**. If not, reprint at 100%.
2. Glue the sheet flat onto the backing, without bubbles or bends. A bent board ruins the calibration.

## Step 2: lens photos (about 25 captures)

Every capture saves all 5 cameras at once; each camera simply uses the photos in which it sees the whole board. Keep hands off the board and keep it still while capturing.

**a. Board face up (for the 3 top cameras), about 12 captures**

- Lay the board on the glass in different places: centre, near each corner, along each edge.
- In about half of the captures, tilt it 20–40° by resting one edge on something (a book, a shoe box).
- Across all captures, the board should have visited every part of each top camera's picture, including the edges and corners.

**b. Board face down (for the 2 bottom cameras), about 12 captures**

- Lay the board **printed side down** on the glass so the cameras underneath can see it.
- Move it around each bottom camera's half of the table, especially into the outer edges and corners of their pictures, where the fisheye bends most.
- Tilt it in some captures by lifting one edge a few centimetres.

Put all these photos in one folder: `I:\project\ED2\calib_lens\`.

## Step 3: where the table is (2–3 positions)

This ties pixels to millimetres on the glass.

1. Choose one corner of the glass as the **origin** and stick a tape arrow there. **X** runs along the long edge of the glass, **Y** along the short edge.
2. Lay the board **face up**, square to the glass edges, with its long side along X and the scale bar towards the origin's long edge.
3. Measure from the origin to the **outer corner of the checker pattern closest to the origin** (the corner of the corner square, not the paper edge). Write down X and Y in mm.
4. Put tape along two sides of the board so you can put it back in exactly the same place. Capture.
5. Turn the board **face down** in the same taped spot (same corner nearest the origin) and capture again.
6. Repeat at 2 more spots spread across the table: one on each half, so both bottom cameras see it.

Put these photos in `I:\project\ED2\calib_table\` and write the measurements in `calib_table\positions.txt`, for example:

```
capture timestamp      side   pattern corner X mm   pattern corner Y mm
20261120_101500        up     150                   120
20261120_101530        down   150                   120
20261120_102010        up     650                   400
20261120_102045        down   650                   400
```

Also note the size of the glass (X × Y in mm).

## Step 4: empty table

Remove everything from the glass (board, tape arrows can stay small) and capture once. Put it in `I:\project\ED2\calib_empty\`.

## Then

Tell Claude the folders are ready. The calibration commands are run from there, each camera's error is checked (under 1 pixel is good), and sizes become available in every scan.
