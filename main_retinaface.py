import pyrealsense2 as rs
import cv2
import numpy as np
from retinaface import RetinaFace

# Configure depth and color streams
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)

config.enable_stream(rs.stream.accel)
config.enable_stream(rs.stream.gyro)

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

        accel_frame = frames.first_or_default(rs.stream.accel)
        gyro_frame = frames.first_or_default(rs.stream.gyro)

        if not aligned_depth_frame or not color_frame:
            continue

        print(">", accel_frame, gyro_frame)

        if accel_frame and gyro_frame:
            # Get acceleration and gyroscope values
            accel = accel_frame.as_motion_frame().get_motion_data()
            gyro = gyro_frame.as_motion_frame().get_motion_data()

            # TODO: Process these values to get orientation
            print("Accel:", accel)
            print("Gyro:", gyro)

        # Convert images to numpy arrays
        depth_image = np.asanyarray(aligned_depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # Detect faces using RetinaFace
        faces = RetinaFace.detect_faces(color_image, model=model)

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

                # Get the 3D coordinates
                x, y, z = rs.rs2_deproject_pixel_to_point(
                    aligned_depth_frame.get_profile().as_video_stream_profile().get_intrinsics(),
                    [centerX, centerY], depth_in_meters)

                cv2.rectangle(color_image, (startX, startY), (endX, endY), (0, 255, 0), 2)
                cv2.putText(color_image, f"3D Coord: {x:.2f}, {y:.2f}, {z:.2f} m", (startX, startY - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(color_image, f"Depth: {depth_in_cm:.2f} cm", (startX, startY - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow('RealSense', color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()
