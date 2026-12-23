---
name: blender
description: Create or change 3D models, scenes, materials and exports in Blender through the blender tool server
---
# Making 3D models in Blender

## When to use
Any request to model, edit, texture, light, render or export something in 3D.

## Tools
Use the Blender tool server. The main tools are:
- mcp__blender__get_scene_info: what is in the scene right now
- mcp__blender__execute_blender_code: run Python (bpy) in the open Blender, argument "code"

You cannot see images. Never claim a model looks right from a picture; check it with numbers.

## Steps
1. Call get_scene_info before changing anything. Do not delete or move objects the user did not ask about.
2. State the plan: the parts of the model, their sizes in metres and where each sits. If size or style is unclear, choose sensible values and say which.
3. Call todo_write with one task per part, then keep it updated.
4. Build one part per execute_blender_code call. Keep each script under about 60 lines.
   - Put new objects in a collection named after the model.
   - Name every object and material.
   - Use bpy.data and bmesh where possible; operators (bpy.ops) depend on the current selection and mode.
   - Set real dimensions, then apply scale.
5. End every script by printing what it made: object names, dimensions, location, vertex and face counts.
6. If a script raises an error, read the message, fix that cause and send the whole corrected script.
7. Add materials with a Principled BSDF node, one material per real material.

## Verify
Run a script that prints for each mesh object: name, dimensions, bounding box minimum and maximum, triangle count, and the number of non-manifold edges. Then check:
- Parts that should touch overlap or meet; nothing floats.
- Nothing sits below the floor (z = 0) unless intended.
- Sizes match the plan.
- Meshes meant for 3D printing have no non-manifold edges.
Fix anything that fails and verify again before saying it is done.

## Export
Only when asked. Use the format the user names (glb, fbx, stl or obj), export just the model's collection, and print the full path of the file.

## Pitfalls
- Never delete the whole scene without being asked.
- Do not save over the user's .blend file without being asked.
- A script that printed no error can still be wrong: always verify.
- Ask before downloading assets or calling any online generator.
