import connection
import pyrealsense2 as rs
import cv2
import numpy as np
import faces_pb2

from retinaface import RetinaFace


def ray_plane_intersection(ray, plane_point, plane_normal):
    ray_origin = np.array([0, 0, 0])  # Assuming camera is at origin
    ray_direction = ray / np.linalg.norm(ray)
    ndotu = plane_normal.dot(ray_direction)
    if abs(ndotu) < 1e-6:
        raise Exception("Ray is parallel to the plane")
    w = ray_origin - plane_point
    si = -plane_normal.dot(w) / ndotu
    Psi = w + si * ray_direction + plane_point
    return Psi


# Establish connection to server
connection.connect()

# Configure depth and color streams
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)

# Start streaming
profile = pipeline.start(config)

# Get the depth sensor's depth scale (to convert depth from units to meters)
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

# Create an align object
align_to = rs.stream.color
align = rs.align(align_to)

# Load RetinaFace model
model = RetinaFace.build_model()

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        aligned_depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not aligned_depth_frame or not color_frame:
            continue

        # Convert images to numpy arrays
        depth_image = np.asanyarray(aligned_depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # Detect faces using RetinaFace
        faces = RetinaFace.detect_faces(color_image, model=model)

        faces_data = []

        if isinstance(faces, dict):
            for face in faces.values():
                facial_area = face['facial_area']

                startX, startY, endX, endY = facial_area

                # Calculate the center of the face
                centerX = (startX + endX) // 2
                centerY = (startY + endY) // 2

                # Get the depth value of the center of the face (in meters)
                depth_in_meters = depth_image[centerY, centerX] * depth_scale
                # Convert depth to centimeters
                depth_in_cm = depth_in_meters * 100


                # Get camera caracteristics
                intrinsics = aligned_depth_frame.get_profile().as_video_stream_profile().get_intrinsics()

                # Get the 3D coordinates
                x, y, z = rs.rs2_deproject_pixel_to_point(
                    intrinsics,
                    [centerX, centerY], depth_in_meters)




                ## Reproject 2D Bounding box into 3d space
                fx = intrinsics.fx
                fy = intrinsics.fy
                cx = intrinsics.ppx
                cy = intrinsics.ppy

                # Create the intrinsic matrix K
                K = np.array([[fx, 0, cx],
                            [0, fy, cy],
                            [0, 0, 1]])

                K_inv = np.linalg.inv(K)


                bbox_2d = np.array([[startX, startY], [endX, endY]]) 
                bbox_2d_ndc = np.hstack((bbox_2d, np.ones((2, 1))))
                rays_3d = np.dot(K_inv, bbox_2d_ndc.T).T
                plane_normal = np.array([0, 0, 1]) 
                plane_point = np.array([x, y, z])

                bbox_3d = [ray_plane_intersection(ray, plane_point, plane_normal) for ray in rays_3d]
                print("3D bounding box corners:", bbox_3d, type(bbox_3d))

                bbox_min = bbox_3d[0] 
                bbox_max = bbox_3d[1]

                # Add face to facedata for sending over network
                faces_data.append({
                    'x': x, 
                    'y': y, 
                    'z': z, 
                    'confidence': face['score'],
                    'bbox_min_x': bbox_min[0],
                    'bbox_min_y': bbox_min[1],
                    'bbox_min_z': bbox_min[2],
                    'bbox_max_x': bbox_max[0],
                    'bbox_max_y': bbox_max[1],
                    'bbox_max_z': bbox_max[2]
                })

                cv2.rectangle(color_image, (startX, startY), (endX, endY), (0, 255, 0), 2)
                cv2.putText(color_image, f"3D Coord: {x:.2f}, {y:.2f}, {z:.2f} m", (startX, startY - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(color_image, f"Depth: {depth_in_cm:.2f} cm", (startX, startY - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
            
            # Send data if available
            faces_message = faces_pb2.Faces()
            for face in faces_data:
                print("Trying to send:", face)

                new_face = faces_message.faces.add()
                new_face.center.x = float(face['x'])
                new_face.center.y = float(face['y'])
                new_face.center.z = float(face['z'])

                new_face.bbox_min.x = float(face['bbox_min_x'])
                new_face.bbox_min.y = float(face['bbox_min_y'])
                new_face.bbox_min.z = float(face['bbox_min_z'])

                new_face.bbox_max.x = float(face['bbox_max_x'])
                new_face.bbox_max.y = float(face['bbox_max_y'])
                new_face.bbox_max.z = float(face['bbox_max_z'])

                new_face.confidence = float(face['confidence'])
                
            serialized_message = faces_message.SerializeToString()       
            connection.send(serialized_message)

        cv2.imshow('RealSense', color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()    
    connection.close()
