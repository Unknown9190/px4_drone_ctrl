import rospy
import time
from ALEX import ALEX
def test_fly_and_print_velocity():
    rospy.init_node('test_fly_node')

    # 实例化ALEX
    alex = ALEX()

    # 起飞到2米高，速度控制参数0.5秒为例（和你之前调用一致）
    print("开始起飞...")
    alex.arm_and_takeoff(2, 1, 0.5)

    # 设定前进速度，例如x方向正向0.5 m/s，y和z方向0
    vx, vy, vz = 0, 0.5, 0.0
    vel_angle = 0  # 如果你需要自定义飞行方向角度，这里改成你需要的弧度

    start_time = time.time()
    print("开始按速度飞行并打印速度...")

    while time.time() - start_time < 1.0:  # 持续1秒
        alex.send_vel(vx, vy, vz, vel_angle)
        # 假设alex有current_velocity_属性，格式为某种包含速度的对象，比如
        # 这里示例打印三个轴的速度，如果不是，需要你根据实际改
        v = getattr(alex, 'current_velocity_', None)
        if v is not None:
            print(f"当前速度 vx={v.x:.3f}, vy={v.y:.3f}, vz={v.z:.3f}")
        else:
            print("当前速度未知或未实现获取速度属性")
        rospy.sleep(0.1)  # 10Hz频率打印

    print("飞行完成，开始降落...")
    alex.land()
    print("降落完成")

if __name__ == "__main__":
    test_fly_and_print_velocity()
