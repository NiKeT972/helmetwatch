# Sample images: credits

All six samples are **AI-generated** (made with Google Gemini by the project owner, who approved their use here).
They show invented factories, not a real site. The small sparkle in some bottom-right corners is the
generator's own mark and is left in on purpose, so nobody mistakes these for real camera footage.

They come from the **test** part of the CCTV-style set (see [`data/README.md`](../data/README.md)), so the
detector never trained on them. Large images were resized to 1600 px wide, and readable lettering was blurred
(the truck side in `02`, stencilled marks on tanks in `04`). The camera names and timestamps are part of the
generated scene.

| file | what it shows | labelled heads |
|---|---|---|
| `01_production_hall.jpg` | production hall, workers walking between machines | 5 helmet, 1 bare |
| `02_truck_loading.jpg` | loading pipes onto a truck at the gate, people close together | 2 helmet, 3 bare |
| `03_yard_two_workers.jpg` | outdoor yard, two workers away from the camera | 2 helmet |
| `04_tank_store_far.jpg` | tank store seen from high up, small distant people | 1 bare (plus one tiny, unlabelled) |
| `05_machines_lowres.jpg` | low-resolution camera, people at machines | 3 helmet |
| `06_office_corridor_lowres.jpg` | low-resolution camera, corridor by an office | 3 helmet |
