# blender_script.py
import bpy
import os
import sys
import glob
import math
from mathutils import Vector

argv = sys.argv
argv = argv[argv.index("--") + 1:]  # "--" 뒤의 인자만 가져옴

INPUT_DIR = argv[0] if len(argv) > 0 else "./raw_models"
OUTPUT_DIR = argv[1] if len(argv) > 1 else "./rendered_dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_lighting():
    # 1. World 배경색 설정
    world = bpy.context.scene.world
    if not world:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes["Background"]
    bg_node.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)  # 흰색 배경
    bg_node.inputs[1].default_value = 1.0  # 강도

    # 2. 3점 조명 (Key, Fill, Back)
    light_data = bpy.data.lights.new(name="Light_Key", type='AREA')
    light_data.energy = 500
    light_obj = bpy.data.objects.new(name="Light_Key", object_data=light_data)
    bpy.context.collection.objects.link(light_obj)
    light_obj.location = (4, -4, 5)
    light_obj.rotation_euler = (math.radians(45), 0, math.radians(45))

    light_data2 = bpy.data.lights.new(name="Light_Fill", type='POINT')
    light_data2.energy = 300
    light_obj2 = bpy.data.objects.new(name="Light_Fill", object_data=light_data2)
    bpy.context.collection.objects.link(light_obj2)
    light_obj2.location = (-4, -2, 3)


def normalize_object(obj):
    # 1. 중심점(Origin)을 지오메트리 중심으로 이동
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')

    # 2. 위치를 (0,0,0)으로 이동
    obj.location = (0, 0, 0)

    # 3. 스케일 조정 (최대 길이를 1.5로 맞춤)
    bbox = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    max_dim = max([input_val - bbox[0][i] for i, input_val in enumerate(bbox[7])])
    if max_dim > 0:
        scale_factor = 1.5 / max_dim
        obj.scale = (scale_factor, scale_factor, scale_factor)
        bpy.ops.object.transform_apply(scale=True)  # 스케일 적용


def render_model(model_path):
    filename = os.path.basename(model_path)
    file_id = os.path.splitext(filename)[0]

    reset_scene()
    setup_lighting()

    # 모델 임포트
    try:
        bpy.ops.import_scene.gltf(filepath=model_path)
    except Exception as e:
        print(f"Import Failed: {e}")
        return

    # 메쉬 오브젝트 찾기
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not mesh_objs:
        return

    # 모든 메쉬를 하나로 조인하거나, 부모를 찾아서 정규화
    for obj in mesh_objs:
        normalize_object(obj)

    # 카메라 세팅
    cam_data = bpy.data.cameras.new(name='Camera')
    cam_obj = bpy.data.objects.new('Camera', cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    # 카메라 위치 (정면 쿼터뷰)
    cam_obj.location = (2.5, -2.5, 2.0)
    # 카메라가 (0,0,0)을 바라보게 회전 (LookAt Constraint 사용)
    constraint = cam_obj.constraints.new(type='TRACK_TO')
    constraint.target = mesh_objs[0]  # 첫번째 오브젝트를 바라봄
    # constraint.track_axis = 'TRACK_NEGATIVE_Z'
    # constraint.up_axis = 'TRACK_Y'
    constraint = cam_obj.constraints.new(type='TRACK_TO')
    constraint.target = mesh_objs[0]  # 첫번째 오브젝트를 바라봄
    constraint.track_axis = 'TRACK_NEGATIVE_Z'  # 카메라는 -Z 방향을 바라봄
    constraint.up_axis = 'UP_Y'  # 카메라의 위쪽은 Y축 (수정됨)

    # 렌더링 설정
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'  # 또는 'BLENDER_EEVEE' (빠름)
    scene.cycles.samples = 64  # 샘플 수 (높으면 느림)
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.image_settings.file_format = 'PNG'

    # 렌더링 실행
    save_path = os.path.join(OUTPUT_DIR, f"{file_id}.png")
    scene.render.filepath = save_path
    bpy.ops.render.render(write_still=True)
    print(f"📸 Saved: {save_path}")


# 메인 루프
glb_files = glob.glob(os.path.join(INPUT_DIR, "*.glb"))
print(f"Total files to process: {len(glb_files)}")

for glb in glb_files:
    render_model(glb)