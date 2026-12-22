World-building tools (for steps 2-4; they write ordinary MJCF you can still edit by hand):
```
./py -m rua_rsi.world.objects segment                    # objects above the table from depth -> segments.png, segments.json
./py -m rua_rsi.world.objects auto --out world.xml       # starter world: table, camera, gripper + one box/cylinder per segment (obj1, obj2, ...)
./py -m rua_rsi.world.objects kinds                      # kinds and parameters: bowl, plate, mug, bottle, basket, tray (hollow), cabinet (sliding drawers), microwave (hinged door), knob, box, cylinder
./py -m rua_rsi.world.objects add bowl --world world.xml --name black_bowl --pos 0.13 -0.07 --radius 0.055 --height 0.05 --color-from-pixel 200 400
./py -m rua_rsi.world.appearance --world world.xml       # paint table, background and objects with the photo; re-run after every change
```
`add` replaces a body with the same name, so rename and refine the `auto` objects (obj3 -> black_bowl, a bowl as a `bowl`, a drawer cabinet as a `cabinet`) and delete bodies that are not objects. Model accurately what the gripper will touch: the fingertips reach about 1 cm below the gripper position (`eef_pos`) and the underside of the hand is 3 cm above it.

