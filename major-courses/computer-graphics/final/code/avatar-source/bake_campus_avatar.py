"""Build the campus student, editable Blender keys, and a compact SZA3 skeletal animation.
blender -b --factory-startup --python-exit-code 1 --python tools/end/bake_campus_avatar.py -- <runtime> <student.blend>
"""
from pathlib import Path
import math
import struct
import sys

import bpy
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from campus_student import student, JOINTS, PIVOTS, COLORS, color, SIDES
from campus_student_actions import pose, WALK_STRIDE, RUN_STRIDE, CLIPS

NAMES = tuple(JOINTS)
INDEX = {name:i for i,name in enumerate(NAMES)}


def game(v):
    """Blender Z 向上，校园 Y 向上。这个刚体旋转同时用于位置、法线和四元数向量部。"""
    return v.x, v.z, -v.y


def armature():
    bones=bpy.data.armatures.new('Student joints')
    rig=bpy.data.objects.new('Campus student',bones)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for name,(parent,point) in JOINTS.items():
        b=bones.edit_bones.new(name)
        b.head=point
        children=[k for k,(p,_) in JOINTS.items() if p==name]
        if name.startswith('Shoe'):
            tail=Vector((0,-.165,-.036))
        elif name.startswith(('Hand','Fingers','Tips')):
            tail=Vector((0,0,-.04))
        else:
            tail=Vector((0,0,.102))
        b.tail=PIVOTS[children[0]] if children else PIVOTS[name]+tail
        if parent:
            b.parent=bones.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    bones.display_type='STICK'
    return rig


def mesh_object(g, rig):
    mesh=bpy.data.meshes.new('Student clothing and body')
    mesh.from_pydata(g.xyz,[],g.faces)
    if mesh.validate():
        raise ValueError('Invalid topology')
    mesh.update()
    student_obj=bpy.data.objects.new('Yuehai student',mesh)
    bpy.context.collection.objects.link(student_obj)
    student_obj.parent=rig
    for name in COLORS:
        mat=bpy.data.materials.new(name)
        mat.use_nodes=True
        rgb=[v/3294.6 if v<=10 else ((v/255.+.055)/1.055)**2.4 for v in color(name)]
        mat.diffuse_color=(*rgb,1.)
        shader=mat.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value=(*rgb,1.)
        shader.inputs['Roughness'].default_value=.82 if name!='Buckle' else .36
        if name=='Buckle':
            shader.inputs['Metallic'].default_value=.64
        mesh.materials.append(mat)
    for f,name in zip(mesh.polygons,g.material):
        f.material_index=list(COLORS).index(name)
        f.use_smooth=len(f.vertices)<=4
    groups={name:student_obj.vertex_groups.new(name=name) for name in JOINTS}
    for i,(a,b,t) in enumerate(g.skin):
        if t<1:groups[a].add([i],1.-t,'REPLACE')
        if t>0:groups[b].add([i],t,'REPLACE')
    # 保留按衣物命名的选择组，便于在 Blender 编辑模式分件调整。
    starts=list(g.sections.items())+[('',len(g.xyz))]
    for (part,i),(_,j) in zip(starts,starts[1:]):
        student_obj.vertex_groups.new(name='Part '+part).add(list(range(i,j)),1.,'REPLACE')
    mod=student_obj.modifiers.new('Campus rig','ARMATURE')
    mod.object=rig
    mod.use_deform_preserve_volume=True
    mesh.calc_loop_triangles()
    return mesh


def mesh_stream(mesh,g):
    verts,indices=[],[]
    remap={}
    for tri in mesh.loop_triangles:
        material=tri.material_index
        for loop in tri.loops:
            i=mesh.loops[loop].vertex_index
            normal=mesh.corner_normals[loop].vector.normalized()
            a,b,weight=g.skin[i]
            uv=((material+.5)/len(COLORS),.5)
            data=struct.pack('<8fHHf',*game(g.xyz[i]),*game(normal),*uv,INDEX[a],INDEX[b],weight)
            if data not in remap:
                remap[data]=len(verts)
                verts.append(data)
            indices.append(remap[data])
    if len(verts)>65535 or len(indices)%3:
        raise ValueError('Invalid student triangle indices')
    return verts,indices


def key_pose(rig, frame, key, prev):
    # 将按世界方向求解的关节转换到 Blender 的各骨骼局部轴。只给根节点加平移。
    worlds={}
    for name in NAMES:
        bone=rig.pose.bones[name]
        parent=JOINTS[name][0]
        rest=bone.bone.matrix_local
        world=Matrix.Translation(key.head(name)) @ key.rotation[name].to_matrix().to_4x4() @ Matrix.Translation(-PIVOTS[name]) @ rest
        basis=rest.inverted()
        if parent:
            basis=basis @ bone.parent.bone.matrix_local @ worlds[parent].inverted()
        basis=basis @ world
        bone.rotation_mode='QUATERNION'
        rotation=basis.to_quaternion()
        if name in prev and rotation.dot(prev[name])<0:
            rotation.negate()
        prev[name]=rotation.copy()
        bone.rotation_quaternion=rotation
        bone.keyframe_insert('rotation_quaternion',frame=frame,group=name)
        if not parent:
            bone.location=basis.to_translation()
            bone.keyframe_insert('location',frame=frame,group=name)
        worlds[name]=world


def make_clips(g,rig,scene):
    frames=[]
    checks=[]
    soles={s:[tuple((v-PIVOTS['Shoe.'+s])[1:]) for v,wt in zip(g.xyz,g.skin)
              if wt[0]=='Shoe.'+s and v.z<.031] for s,_ in SIDES}
    for label,start,count,loop in CLIPS:
        prev={}
        scene.timeline_markers.new(label,frame=start)
        worst=0.
        for i in range(count+int(loop)):
            u=i/(count if loop else count-1)
            key=pose(label,u,soles)
            worst=max(worst,key.shortfall)
            key_pose(rig,start+i,key,prev)
            if i in (0,count//3,count-1):
                checks.append((start+i,key))
            if i==count:continue
            lowest=min(key.head('Shoe.'+side).z+(key.rotation['Shoe.'+side] @ Vector((0,y,z))).z
                       for side,_ in SIDES for y,z in soles[side])
            values=[*game(key.head('Hips')),max(0.,lowest)]
            for name in NAMES:
                q=key.local[name].normalized()
                values.extend((q.w,q.x,q.z,-q.y))
            if not all(map(math.isfinite,values)) or lowest<-.001 or lowest>.31:
                raise ValueError(f'Invalid {label} frame {i}')
            frames.append(struct.pack(f'<{len(values)}f',*values))
        if worst>.0001:
            raise ValueError(f'{label} ankle outside reach by {worst} m')
    action=rig.animation_data.action
    action.name='Yuehai student | locomotion'
    for layer in action.layers:
        for strip in layer.strips:
            for slot in action.slots:
                bag=strip.channelbag(slot)
                if bag:
                    for curve in bag.fcurves:
                        for k in curve.keyframe_points:
                            k.interpolation='LINEAR'
    # 检查工程文件中实际设置的骨骼是否与导出的关节坐标重合。
    max_error=0.
    for frame,key in checks:
        scene.frame_set(frame)
        for name in NAMES:
            max_error=max(max_error,(key.head(name)-rig.pose.bones[name].head).length)
    print('Blender joint error (m):',max_error)
    if max_error>.0001:
        raise ValueError('Blender rig differs from exported animation')
    return frames


def main(runtime,blend_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=30
    scene.frame_end=CLIPS[-1][1]+CLIPS[-1][2]-1
    rig=armature()
    g=student()
    mesh=mesh_object(g,rig)
    vertices,indices=mesh_stream(mesh,g)
    keys=make_clips(g,rig,scene)
    scene.frame_set(1)
    blend_path.parent.mkdir(parents=True,exist_ok=True)
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.shading.color_type='MATERIAL'
            area.spaces.active.region_3d.view_location=Vector((0,0,.90))
            area.spaces.active.region_3d.view_distance=2.82
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path),compress=True)
    runtime.mkdir(parents=True,exist_ok=True)
    with (runtime/'student.sza').open('wb') as file:
        # 先写绑定网格，再写关节的局部四元数。每个顶点只保留两个权重，不展开每一帧的变形网格。
        file.write(struct.pack('<4s10I2f',b'SZA3',len(vertices),len(indices),len(JOINTS),
                               *(clip[2] for clip in CLIPS),WALK_STRIDE,RUN_STRIDE))
        for name,(parent,_) in JOINTS.items():
            file.write(struct.pack('<i3f',INDEX[parent] if parent else -1,*game(PIVOTS[name])))
        file.writelines(vertices)
        file.write(struct.pack(f'<{len(indices)}H',*indices))
        file.writelines(keys)
    row=b''.join(color(name)*16 for name in COLORS)
    (runtime/'student.ppm').write_bytes(f'P6\n{len(COLORS)*16} 8\n255\n'.encode('ascii')+row*8)
    print(f'Baked {len(indices)//3} triangles, {len(vertices)} bind vertices, {len(JOINTS)} joints, {len(keys)} keys.')


if __name__=='__main__':
    args=[Path(arg).resolve() for arg in sys.argv[sys.argv.index('--')+1:]]
    # 兼容以前的三个参数调用，新角色由脚本直接建模，无需用到旧 GLB。
    if len(args)==3:
        args=args[1:]
    main(*args)
