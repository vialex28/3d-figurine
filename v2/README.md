# Portrait mode · v2

[Setup and requirements](../README.md) · [Compose configuration](compose.yaml) · [Server](app/server.py)

Run these commands from `v2` with the service running. Replace `JOB_ID` with the value after `?job=` in the browser address bar. **Back up any results you want to keep before rerunning a job.** A rerun overwrites files in that job’s directory.

## Reuse a preset

List the [available presets](http://127.0.0.1:8012/api/presets) with `GET /api/presets`. Pass a preset name as a multipart field to `POST /api/jobs`. Explicit form fields override the preset. The service saves the resolved settings in the job’s `params.json`. Omitting the preset keeps the standard behavior.

```bash
curl -F preset=true20 -F front=@front.jpg -F profile1=@left.jpg -F profile2=@right.jpg -F body=@body.jpg http://127.0.0.1:8012/api/jobs
```

Use `curl.exe` in Windows PowerShell. Replace the example filenames with your own. See [setup and preset descriptions](../README.md) for the expected camera angles.

## Model verification

The [model lock](app/weights.lock.json) applies to v2. Both on-demand loading and the bulk download use the same revisions. During generation the container caches successful checks for large files until their path, file identity, size or timestamps change. The CLI always verifies every byte. Paint patches a temporary copy of the UNet loader to avoid modifying the original cache. The original and locally converted 3DDFA file pairs have separate checksums.

Run these offline tests to check the preset API, checksum failures and temporary Paint patch without dispatching GPU jobs.

```bash
docker compose -p figurinev2 exec -T portrait python test_setup.py
```

## Pipeline stages

| Stage | What it does | Output |
| --- | --- | --- |
| `s1_prepare` | Removes backgrounds, detects landmarks, crops photos and checks profile direction | `prep/`, `prep.json` |
| `s2_shapes` | Generates head and body meshes on the GPU | `shapes/head_raw.ply`, `shapes/body_raw.ply` |
| `s3_head` | Orients the head, fits facial landmarks and transfers color | `head/head.ply`, `head/portrait.json` |
| `s3b_detail` | Refines the face in Portrait 512 mode, optionally using 3DDFA | `head/detail.ply`, `head/details.json` |
| `s4_body` | Estimates head placement and transfers body color | `body/body.ply` |
| `s4t_texture` | Optionally generates a body texture | `body/body_tex.ply` on success |
| `s5_assemble` | Joins the neck, scales the figure, adds the base and checks the mesh | `figure/figure.json` |
| `s6_export` | Builds the palette and exports the model | `out/figure.3mf`, `out/preview.glb` |

Bust jobs skip body generation. Some files appear only when face detection succeeds. Check `warnings.json` for warnings and `state.json` for job status and stage timings. Landmark alignment error measures pixel distances. It cannot tell you how closely the portrait resembles the person.

## Verify the result

Find your job in the [local API](http://127.0.0.1:8012/api/jobs). Check the assembled mesh for self-intersections.

```bash
docker compose -p figurinev2 exec -T portrait python check_surface.py JOB_ID
```

The expected result is `self-intersecting faces 0`. Next, check the exported 3MF file.

```bash
docker compose -p figurinev2 exec -T portrait python /tools/verify.py JOB_ID
```

The script checks archive integrity, mesh volume, connected components, degenerate faces, dimensions and triangle count. Review the toolpaths in your slicer before printing.

## Rerun from an intermediate stage

The **Recalculate** button (**Пересчитать**) starts at `s5_assemble` and runs through export. To repeat facial refinement while keeping the generated shapes, wait for the queue to empty and run the following command.

```bash
docker compose -p figurinev2 exec -T -e FROM_STAGE=s3b_detail portrait python replay.py JOB_ID
```

Keep the original job files in `data/jobs/JOB_ID/` and the outputs of all preceding stages. If you change the head model, restart at `s2_shapes`, which uses the GPU. Create a new job if you change the input photos.

## Experimental settings

These developer options live in the job’s `params.json`. Wait for active jobs to finish and back up the original file before editing. Set `FROM_STAGE` in the replay command to the stage listed below.

| Key | Restart at | Effect |
| --- | --- | --- |
| `head_model` | `s2_shapes` | `auto` selects `single` for a front view alone in portrait mode and `mv` otherwise. Explicit choices are `single`, `mv` and `turbo`. |
| `allow_oblique_profile` | `s1_prepare` | Accepts oblique views between 60° and 75°. These can distort the head shape. |
| `face_finish`, `natural_portrait` | `s3b_detail` | Adjust how the pipeline shapes eyebrows, eyelids, lips and the hairline. |
| `profile_detail` | `s3b_detail` | Applies specialized beard relief and ear processing. Inspect the result carefully on new subjects. |
| `reference_head_ratio` | `s5_assemble` | Sets the baseline ratio of head height to body height. The pipeline multiplies it by `head_scale`. One test used 0.126 and 1.12 respectively. |
| `body_relief` | `s5_assemble` | Set to `dec20` to enable the [number 9 sports jersey](app/stages/jersey.py). The seams, watch, hands and shoes were positioned for one specific mesh generated at 150 mm with a base. |

### Adapt the sports jersey

The jersey relief is off by default. Generate a standard figurine first and inspect `figure/figure.ply`. Coordinates are in millimeters, with Y pointing up and +Z pointing forward. Adjust the feature positions in `jersey.py` to fit your figure, rerun from `s5_assemble` and verify the mesh. The original test photos and intermediate meshes are excluded from the repository.
