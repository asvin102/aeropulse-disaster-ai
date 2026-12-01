# Single-Pass Drone Video to Accurate 3D Model — SIH 2026 Prototype

## Run
1. Extract this ZIP.
2. Open `index.html` in Chrome/Edge.
3. Upload a prerecorded drone video (MP4/WebM/MOV).
4. Click **Start 3D Reconstruction**.

## What this prototype demonstrates
- Video upload instead of a live-drone feed.
- Frame extraction stage.
- AI depth estimation stage.
- Visual SLAM + GPS/metadata fusion stage.
- Dynamic-object/occlusion filtering stage.
- 3D point-cloud/mesh visualization stage.

## Important
This is a presentation-ready UI/interaction prototype. The generated point cloud is a visual simulation of the final reconstruction stage. For the engineering implementation, replace the simulated stages with actual frame extraction, monocular depth estimation, visual-inertial/visual SLAM, GPS/EXIF/flight-log fusion, dynamic-object segmentation, and mesh/texture reconstruction.

## 30-second demo script
“First, we upload the single prerecorded drone video captured in one flight. The system extracts representative frames, estimates depth using AI, tracks camera motion using visual SLAM, and fuses GPS or flight metadata. It then removes dynamic objects and handles occlusions before producing a georeferenced 3D representation. This is designed for situations where we cannot make multiple drone passes.”
