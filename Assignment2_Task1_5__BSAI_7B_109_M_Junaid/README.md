# Assignment 2 Visual Perception, Cognitive Load & Channel Effectiveness
**Student Name:** Muhammad Junaid  
**Degree:** Bachelor of Science in Artificial Intelligence (BSAI - 7th Semester)  
**Institution / Base:** Lahore, Pakistan  

---

## Repository Structure
```text
Assignment2_Task1_5__BSAI_7B_109_M_Junaid/
│
├── data/
│   ├── car_crashes.csv
│   ├── channel_results.csv
│   ├── channel_trials.csv
│   ├── gapminder.csv
│   ├── gestalt_results.csv
│   ├── iris.csv
│   ├── participant.txt
│   ├── search_results.csv
│   └── stimuli_search.csv
│
├── exports/
│   ├── task1_response_time_slopes.png
│   ├── task1_three_conditions.png
│   ├── task2_connection_fight.png
│   ├── task2_proximity_tips.png
│   ├── task2_six_gestalt_panels.png
│   ├── task3_bad_overloaded.png
│   ├── task3_chunked.png
│   ├── task3_five_step_declutter.png
│   ├── task3_overstripped.png
│   ├── task3_tips_reference_line.png
│   └── task4_five_channels.png
│
├── task1.ipynb
├── task2.ipynb
├── task3.ipynb
└── task4.ipynb
Task Summary

Task 1 — Visual Search
Tests colour, shape, and conjunction search across increasing set sizes. Real-reader response times are analysed using response-time slopes.

Task 2 — Gestalt Principles
Demonstrates proximity, similarity, enclosure, continuity, closure, and connection, including real-reader grouping observations and a controlled connection-versus-other-cues comparison.

Task 3 — Cognitive Load and Data-Ink
Starts from a deliberately overloaded chart, classifies cognitive load, progressively removes extraneous visual elements, applies working-memory chunking, demonstrates over-stripping, and shows how useful additional ink can reduce cognitive effort.

Task 4 — Channel Effectiveness
Tests position, length, angle, area, and colour lightness using 30 real-reader ratio-estimation trials. Observed mean absolute errors are compared descriptively with the established perceptual-channel ranking.

Task 5 — Perception Redesign Capstone
Redesigns a 142-country Gapminder spaghetti chart around one Pakistan-versus-world message. The final design uses one pop-out series, grey context, Gestalt continuity, common-scale position, explicit sample information, and a real-reader comprehension test.

Reproducibility and Setup

The notebooks use relative paths and expect datasets to remain inside the data/ directory.

Required Python packages are:

numpy
pandas
matplotlib
IPython

Open the assignment directory as the working directory before running the notebooks.

For final submission, each notebook should be executed from top to bottom with no errors and saved with its outputs visible.

Human Experiments

Tasks 1, 2, and 4 contain real-reader experimental measurements. Task 5 contains a real-reader one-sentence interpretation of the redesigned chart.

The notebooks report observed results as collected, including results that disagree with expected perceptual theory. Because these experiments use only one reader and small samples, they are interpreted descriptively rather than as population-level statistical evidence.

Required Export

The Task 5 capstone figure is saved as:

exports/perception_redesign.png

at 300 DPI using bbox_inches="tight".

Task 3 also includes its required deliberately overloaded BAD EXAMPLE export.

Notes

The Task 1 brief contains a numerical inconsistency: it mentions 18 trials while also requiring target-present and target-absent trials for every combination of 3 conditions and 5 set sizes. Full coverage requires:

3 conditions × 5 set sizes × 2 target states = 30 trials

The notebook therefore uses 30 trials and documents this decision explicitly.