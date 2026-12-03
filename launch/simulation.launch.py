import os
import re
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    package_name = 'my_car_simulation'
    pkg_share = get_package_share_directory(package_name)
    xacro_file = os.path.join(pkg_share, 'urdf', 'robot.urdf.xacro')
    traffic_xacro_file = os.path.join(pkg_share, 'urdf', 'traffic_car.urdf.xacro')
    controller_config = os.path.join(pkg_share, 'config', 'car_controller.yaml')

    robot_description_raw = xacro.process_file(
        xacro_file,
        mappings={'controller_config_path': controller_config}
    ).toxml()
    robot_description_raw = re.sub(r'<!--.*?-->', '', robot_description_raw, flags=re.DOTALL)

    traffic_description_raw = xacro.process_file(traffic_xacro_file).toxml()
    traffic_description_raw = re.sub(r'<!--.*?-->', '', traffic_description_raw, flags=re.DOTALL)

    world = os.path.join(pkg_share, 'worlds', 'track.world')
    models_path = os.path.join(pkg_share, 'models')
    gazebo_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH',
        value=[models_path + ':' + os.environ.get('GAZEBO_MODEL_PATH', '')]
    )

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_raw, 'use_sim_time': True}]
    )

    node_traffic_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='traffic_robot_state_publisher',
        namespace='traffic_car',
        output='screen',
        parameters=[{'robot_description': traffic_description_raw, 'use_sim_time': True}]
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')]),
        launch_arguments={'world': world}.items()
    )

    spawn_entity = TimerAction(
        period=6.0,
        actions=[
            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                arguments=[
                    '-topic', 'robot_description',
                    '-entity', 'ackermann_car',
                    '-x', '20.0',
                    '-y', '-1.35',
                    '-z', '0.05',
                    '-R', '0.0',
                    '-P', '0.0',
                    '-Y', '0.0',
                ],
                output='screen'
            )
        ]
    )

    # Xe giả định xuất phát tại x = 11.0m trên làn trái (y = +0.25m) để bắt kịp xe chủ đúng đoạn cao tốc
    spawn_traffic_car = TimerAction(
        period=7.5,
        actions=[
            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                arguments=[
                    '-topic', '/traffic_car/robot_description',
                    '-entity', 'traffic_car',
                    '-x', '11.0',
                    '-y', '0.25',
                    '-z', '0.05',
                    '-R', '0.0',
                    '-P', '0.0',
                    '-Y', '0.0',
                ],
                output='screen'
            )
        ]
    )

    joint_state_broadcaster_spawner = TimerAction(
        period=15.0,
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=[
                    'joint_state_broadcaster',
                    '--controller-manager', '/controller_manager',
                    '--controller-manager-timeout', '30',
                ],
                output='screen',
            )
        ]
    )

    ackermann_steering_controller_spawner = TimerAction(
        period=17.0,
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=[
                    'ackermann_steering_controller',
                    '--controller-manager', '/controller_manager',
                    '--controller-manager-timeout', '30',
                ],
                output='screen',
            )
        ]
    )

    yolopv2_node = TimerAction(
        period=19.0,
        actions=[
            Node(
                package='my_car_simulation',
                executable='yolopv2_node.py',
                name='yolopv2_perception_node',
                output='screen',
                parameters=[{
                    'use_sim_time': True,
                    'use_gpu': True,
                    'use_fp16': True,
                    'img_size': 640,
                    'conf_thres': 0.30,
                    'iou_thres': 0.45,
                    'weights_path': os.path.join(pkg_share, 'weights', 'yolopv2.pt'),
                }],
            )
        ]
    )

    nmpc_node = TimerAction(
        period=20.0,
        actions=[
            Node(
                package='my_car_simulation',
                executable='nmpc_node.py',
                name='microcontroller_nmpc_node',
                output='screen',
                parameters=[{'use_sim_time': True}],
            )
        ]
    )

    sensor_monitor_node = TimerAction(
        period=20.0,
        actions=[
            Node(
                package='my_car_simulation',
                executable='sensor_monitor_node.py',
                name='sensor_monitor_node',
                output='screen',
                parameters=[{'use_sim_time': True}],
            )
        ]
    )

    image_view_node = TimerAction(
        period=20.0,
        actions=[
            Node(
                package='image_view',
                executable='image_view',
                name='camera_view',
                output='screen',
                remappings=[('image', '/camera/lane_debug')],
                parameters=[{'window_name': 'Car Dashboard & Camera HUD'}],
            )
        ]
    )

    traffic_car_node = TimerAction(
        period=20.0,
        actions=[
            Node(
                package='my_car_simulation',
                executable='traffic_car_node.py',
                name='traffic_car_node',
                output='screen',
                parameters=[{
                    'use_sim_time': True,
                    'scenario_mode': 'cut_in',
                    'traffic_speed': 1.65,
                    'post_cut_in_speed': 1.45,
                    'cut_in_start_x': 59.5,
                    'cut_in_length': 6.5,
                }],
            )
        ]
    )

    return LaunchDescription([
        gazebo_model_path,
        node_robot_state_publisher,
        node_traffic_state_publisher,
        gazebo,
        spawn_entity,
        spawn_traffic_car,
        joint_state_broadcaster_spawner,
        ackermann_steering_controller_spawner,
        yolopv2_node,
        nmpc_node,
        traffic_car_node,
        sensor_monitor_node,
        image_view_node,
    ])