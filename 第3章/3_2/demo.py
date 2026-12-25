import pygame
import sys
import math
import random
from pygame.locals import *

from 第三章 import lg

# 初始化pygame
pygame.init()

# 屏幕尺寸
WIDTH, HEIGHT = 1280, 720
NUM_OBSTACLES = 7
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption('基于包容式架构的反应式机器人模拟')

# 颜色定义
WHITE = (255, 255, 255)  # 白色
BLACK = (0, 0, 0)  # 黑色
RED = (255, 0, 0)  # 红色
GREEN = (0, 255, 0)  # 绿色
BLUE = (0, 0, 255)  # 蓝色
GRAY = (200, 200, 200)  # 灰色
YELLOW = (255, 255, 0)  # 黄色
ORANGE = (255, 165, 0)  # 橙色
PURPLE = (128, 0, 128)  # 紫色
CYAN = (0, 255, 255)  # 青色

# 行为颜色映射
BEHAVIOR_COLORS = {
    "紧急避障": RED,
    "预防避障": ORANGE,
    "沿墙跟随": YELLOW,
    "随机探索": GREEN,
    "直线运动": BLUE  # 新增直线运动行为
}


# 基于包容式架构的机器人类
class Robot:
    def __init__(self, x, y, radius=20, sensor_count=7, sensor_length=150):
        # 机器人位置和物理属性
        self.x = x
        self.y = y
        self.radius = radius
        self.angle = random.uniform(0, 2 * math.pi)  # 随机初始角度
        self.speed = 2.0  # 默认速度
        self.sensor_length = sensor_length  # 传感器探测距离
        self.sensor_count = sensor_count  # 传感器数量
        self.sensor_spread = math.pi * 1.2  # 传感器展开角度（216度）

        # 行为状态
        self.current_behavior = "直线运动"  # 初始行为改为直线运动
        self.behavior_history = []  # 行为历史记录
        self.cleaning_progress = 0  # 清洁进度

        # 轨迹跟踪
        self.trajectory = []  # 轨迹点列表
        self.max_trajectory_length = 200  # 最大轨迹长度

        # 控制参数
        self.obstacle_memory = []  # 记忆最近遇到的障碍物
        self.obstacle_threshold = sensor_length * 0.5  # 障碍物检测阈值

        # 初始化智能体
        self.graph = lg.graph

    def draw(self, surface):
        """在屏幕上绘制机器人及其传感器"""
        # 根据当前行为状态绘制机器人身体
        behavior_color = BEHAVIOR_COLORS.get(self.current_behavior, GREEN)
        pygame.draw.circle(surface, behavior_color, (int(self.x), int(self.y)), self.radius)

        # 绘制方向指示器
        end_x = self.x + math.cos(self.angle) * self.radius
        end_y = self.y + math.sin(self.angle) * self.radius
        pygame.draw.line(surface, BLACK, (self.x, self.y), (end_x, end_y), 3)

        # 绘制传感器，根据距离进行颜色编码
        readings = self.get_sensor_readings([])  # 空障碍物列表仅用于绘制
        for i in range(self.sensor_count):
            # 计算每个传感器的角度
            sensor_angle = self.angle - self.sensor_spread / 2 + i * self.sensor_spread / (self.sensor_count - 1)
            # 计算传感器终点
            end_x = self.x + math.cos(sensor_angle) * self.sensor_length
            end_y = self.y + math.sin(sensor_angle) * self.sensor_length

            # 根据距离进行颜色编码
            reading = readings[i] if i < len(readings) else self.sensor_length
            if reading > self.sensor_length * 0.6:
                color = GREEN  # 安全距离 - 绿色
            elif reading > self.sensor_length * 0.3:
                color = ORANGE  # 警告距离 - 橙色
            else:
                color = RED  # 危险距离 - 红色

            # 绘制传感器线
            pygame.draw.line(surface, color, (self.x, self.y), (end_x, end_y), 2)

    def get_sensor_readings(self, obstacles):
        """获取所有传感器的读数"""
        readings = []

        for i in range(self.sensor_count):
            # 计算传感器角度
            sensor_angle = self.angle - self.sensor_spread / 2 + i * self.sensor_spread / (self.sensor_count - 1)

            # 计算传感器终点
            end_x = self.x + math.cos(sensor_angle) * self.sensor_length
            end_y = self.y + math.sin(sensor_angle) * self.sensor_length

            # 寻找最近的障碍物交点
            closest_dist = self.sensor_length  # 初始化为最大传感器长度

            # 检查障碍物
            for obstacle in obstacles:
                # 检查线段是否与障碍物（矩形）相交
                dist = self.line_rect_intersection(
                    self.x, self.y, end_x, end_y,
                    obstacle.rect
                )

                if dist and dist < closest_dist:
                    closest_dist = dist

            # 检查屏幕边界交点（改进的检测）
            border_dist = self.improved_border_intersection(self.x, self.y, end_x, end_y)
            if border_dist and border_dist < closest_dist:
                closest_dist = border_dist

            readings.append(closest_dist)

        return readings

    def improved_border_intersection(self, x1, y1, x2, y2):
        """改进的边界检测，考虑机器人半径"""
        # 定义边界线（左、右、上、下）
        borders = [
            (0, 0, 0, HEIGHT),  # 左边界
            (WIDTH, 0, WIDTH, HEIGHT),  # 右边界
            (0, 0, WIDTH, 0),  # 上边界
            (0, HEIGHT, WIDTH, HEIGHT)  # 下边界
        ]

        closest_dist = None

        for bx1, by1, bx2, by2 in borders:
            # 计算线段交点
            intersection = self.line_line_intersection(x1, y1, x2, y2, bx1, by1, bx2, by2)
            if intersection:
                ix, iy = intersection
                dist = math.sqrt((ix - x1) ** 2 + (iy - y1) ** 2)
                # 调整机器人半径以更早检测障碍物
                adjusted_dist = dist - self.radius
                if adjusted_dist < 0:
                    adjusted_dist = 0
                if closest_dist is None or adjusted_dist < closest_dist:
                    closest_dist = adjusted_dist

        return closest_dist

    def line_rect_intersection(self, x1, y1, x2, y2, rect):
        """计算线段与矩形的交点"""
        # 获取矩形边作为线段
        left = (rect.left, rect.top, rect.left, rect.bottom)
        right = (rect.right, rect.top, rect.right, rect.bottom)
        top = (rect.left, rect.top, rect.right, rect.top)
        bottom = (rect.left, rect.bottom, rect.right, rect.bottom)

        rect_edges = [left, right, top, bottom]

        closest_dist = None

        # 检查与矩形每条边的交点
        for rx1, ry1, rx2, ry2 in rect_edges:
            intersection = self.line_line_intersection(x1, y1, x2, y2, rx1, ry1, rx2, ry2)
            if intersection:
                ix, iy = intersection
                dist = math.sqrt((ix - x1) ** 2 + (iy - y1) ** 2)
                # 调整机器人半径以更早检测障碍物
                adjusted_dist = dist - self.radius
                if adjusted_dist < 0:
                    adjusted_dist = 0
                if closest_dist is None or adjusted_dist < closest_dist:
                    closest_dist = adjusted_dist

        return closest_dist

    def line_border_intersection(self, x1, y1, x2, y2):
        """计算线段与屏幕边界的交点"""
        # 定义边界线（左、右、上、下）
        borders = [
            (0, 0, 0, HEIGHT),  # 左边界
            (WIDTH, 0, WIDTH, HEIGHT),  # 右边界
            (0, 0, WIDTH, 0),  # 上边界
            (0, HEIGHT, WIDTH, HEIGHT)  # 下边界
        ]

        closest_dist = None

        for bx1, by1, bx2, by2 in borders:
            # 计算线段交点
            intersection = self.line_line_intersection(x1, y1, x2, y2, bx1, by1, bx2, by2)
            if intersection:
                ix, iy = intersection
                dist = math.sqrt((ix - x1) ** 2 + (iy - y1) ** 2)
                if closest_dist is None or dist < closest_dist:
                    closest_dist = dist

        return closest_dist

    def line_line_intersection(self, x1, y1, x2, y2, x3, y3, x4, y4):
        """计算两条线段的交点"""
        # 计算行列式
        den = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)

        # 如果行列式为零，则线段平行
        if den == 0:
            return None

        ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / den
        ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / den

        # 检查交点是否在两条线段内
        if 0 <= ua <= 1 and 0 <= ub <= 1:
            # 计算交点坐标
            x = x1 + ua * (x2 - x1)
            y = y1 + ua * (y2 - y1)
            return (x, y)

        return None

    def reactive_control(self, sensor_readings):
        """反应式控制核心 - 仅在检测到障碍物时使用agent进行决策"""
        # 检查是否有障碍物接近
        min_reading = min(sensor_readings) if sensor_readings else self.sensor_length

        # 如果没有检测到障碍物，保持直线运动
        if min_reading > self.obstacle_threshold:
            self.speed = 2.0  # 保持正常速度
            self.current_behavior = "直线运动"
            return  # 不调用agent，直接返回

        # 只有在检测到障碍物时才调用agent进行决策
        # 传感器分组：左、前左、前、前右、右
        left_sensors = sensor_readings[:2]  # 前2个传感器（左侧）
        front_sensors = sensor_readings[2:5]  # 中间3个传感器（前方）
        right_sensors = sensor_readings[5:]  # 后2个传感器（右侧）

        # 计算最小距离
        min_left = min(left_sensors) if left_sensors else self.sensor_length
        min_front = min(front_sensors) if front_sensors else self.sensor_length
        min_right = min(right_sensors) if right_sensors else self.sensor_length

        # 计算平均距离以获得更平滑的行为
        avg_left = sum(left_sensors) / len(left_sensors) if left_sensors else self.sensor_length
        avg_right = sum(right_sensors) / len(right_sensors) if right_sensors else self.sensor_length

        # 准备agent输入数据
        sensor_data = {
            "min_front": min_front,
            "avg_left": avg_left,
            "avg_right": avg_right,
            "min_left": min_left,
            "min_right": min_right
        }

        try:
            # 使用agent进行决策
            reply = self.graph.invoke(sensor_data)
            action_step = reply["action_step"]

            # 应用agent的决策结果
            self.speed = action_step.speed
            self.angle += action_step.angle  # 注意：这里是累加角度变化
            self.current_behavior = action_step.current_behavior

        except Exception as e:
            # 如果agent调用失败，使用备用策略
            print(f"Agent决策失败: {e}, 使用备用策略")
            # 简单的避障策略
            if min_front < self.obstacle_threshold * 0.7:
                # 前方有障碍物，转向
                if min_left > min_right:
                    self.angle -= math.pi / 4  # 向左转
                else:
                    self.angle += math.pi / 4  # 向右转
                self.current_behavior = "紧急避障"
            self.speed = 1.5  # 减速

    def update(self, obstacles):
        """更新机器人状态"""
        # 模拟清洁进度（仅在探索和沿墙行为时增加）
        if self.current_behavior in ["直线运动", "随机探索", "沿墙跟随"]:
            self.cleaning_progress += 0.1

        # 获取传感器读数
        readings = self.get_sensor_readings(obstacles)

        # 应用基于包容式架构的反应式控制
        self.reactive_control(readings)

        # 移动机器人
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed

        # 保持机器人在边界内，改进碰撞处理
        collision = False
        if self.x < self.radius:
            self.x = self.radius
            collision = True
        elif self.x > WIDTH - self.radius:
            self.x = WIDTH - self.radius
            collision = True

        if self.y < self.radius:
            self.y = self.radius
            collision = True
        elif self.y > HEIGHT - self.radius:
            self.y = HEIGHT - self.radius
            collision = True

        # 如果发生碰撞，改变方向
        if collision:
            self.angle += math.pi / 2  # 90度转向
            self.current_behavior = "紧急避障"

        # 记录轨迹
        self.trajectory.append((self.x, self.y))
        if len(self.trajectory) > self.max_trajectory_length:
            self.trajectory.pop(0)  # 移除最旧的轨迹点

        # 记录行为历史
        self.behavior_history.append(self.current_behavior)
        if len(self.behavior_history) > 50:
            self.behavior_history.pop(0)  # 移除最旧的行为记录


# 障碍物类
class Obstacle:
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        # 创建矩形对象用于碰撞检测
        self.rect = pygame.Rect(x - width // 2, y - height // 2, width, height)

    def draw(self, surface):
        """在屏幕上绘制障碍物"""
        pygame.draw.rect(surface, RED, self.rect)


# 获取支持中文字体的函数
def get_chinese_font(size):
    """尝试获取支持中文的字体"""
    # 尝试常见的中文字体
    chinese_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'FangSong']
    for font_name in chinese_fonts:
        try:
            return pygame.font.SysFont(font_name, size)
        except:
            continue
    # 如果没有可用的中文字体，回退到Arial
    return pygame.font.SysFont('Arial', size)


# 主函数
def main():
    clock = pygame.time.Clock()

    # 创建机器人（放置在屏幕中央）
    robot = Robot(WIDTH // 2, HEIGHT // 2)

    # 创建障碍物（战略性放置）
    obstacles = []
    for _ in range(NUM_OBSTACLES):
        width = random.randint(40, 100)
        height = random.randint(40, 100)
        # 确保障碍物不会太靠近边界
        x = random.randint(width // 2 + 50, WIDTH - width // 2 - 50)
        y = random.randint(height // 2 + 50, HEIGHT - height // 2 - 50)
        obstacles.append(Obstacle(x, y, width, height))

    # UI字体 - 使用中文字体
    font = get_chinese_font(16)  # 普通字体
    title_font = get_chinese_font(24)  # 标题字体

    # 主游戏循环
    running = True
    while running:
        # 处理事件
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    running = False
                elif event.key == K_r:  # 重置机器人位置
                    robot.x = WIDTH // 2
                    robot.y = HEIGHT // 2
                    robot.angle = random.uniform(0, 2 * math.pi)
                    robot.cleaning_progress = 0
                    robot.trajectory = []
                    robot.behavior_history = []
                elif event.key == K_n:  # 生成新障碍物
                    obstacles = []
                    for _ in range(NUM_OBSTACLES):
                        width = random.randint(40, 100)
                        height = random.randint(40, 100)
                        x = random.randint(width // 2 + 50, WIDTH - width // 2 - 50)
                        y = random.randint(height // 2 + 50, HEIGHT - height // 2 - 50)
                        obstacles.append(Obstacle(x, y, width, height))

        # 更新机器人状态
        robot.update(obstacles)

        # 绘制所有内容
        screen.fill(WHITE)  # 清空屏幕为白色

        # 绘制轨迹
        if len(robot.trajectory) > 1:
            for i in range(1, len(robot.trajectory)):
                start_pos = robot.trajectory[i - 1]
                end_pos = robot.trajectory[i]
                pygame.draw.line(screen, GRAY, start_pos, end_pos, 1)

        # 绘制所有障碍物
        for obstacle in obstacles:
            obstacle.draw(screen)

        # 绘制机器人
        robot.draw(screen)

        # 绘制UI面板
        pygame.draw.rect(screen, (240, 240, 240), (10, 10, 300, 160))

        # 显示标题
        title = title_font.render("反应式机器人控制系统", True, BLACK)
        screen.blit(title, (20, 20))

        # 显示当前行为
        behavior_text = font.render(f"当前行为: {robot.current_behavior}", True,
                                    BEHAVIOR_COLORS.get(robot.current_behavior, BLACK))
        screen.blit(behavior_text, (20, 60))

        # 显示清洁进度
        cleaning_text = font.render(f"清洁进度: {robot.cleaning_progress:.1f}%", True, BLACK)
        screen.blit(cleaning_text, (20, 85))

        # 显示行为统计
        if robot.behavior_history:
            behavior_stats = {}
            for behavior in robot.behavior_history:
                behavior_stats[behavior] = behavior_stats.get(behavior, 0) + 1

            y_pos = 110
            for behavior, count in behavior_stats.items():
                percentage = (count / len(robot.behavior_history)) * 100
                stat_text = font.render(f"{behavior}: {percentage:.1f}%", True, BEHAVIOR_COLORS.get(behavior, BLACK))
                screen.blit(stat_text, (20, y_pos))
                y_pos += 20

        # 显示操作说明
        instructions = [
            "R: 重置机器人位置和状态",
            "N: 生成新障碍物",
            "ESC: 退出模拟"
        ]

        for i, text in enumerate(instructions):
            text_surface = font.render(text, True, BLACK)
            screen.blit(text_surface, (WIDTH - 250, 20 + i * 25))

        # 显示行为颜色图例
        legend_title = font.render("行为颜色说明:", True, BLACK)
        screen.blit(legend_title, (WIDTH - 250, 100))

        y_offset = 125
        for behavior, color in BEHAVIOR_COLORS.items():
            pygame.draw.rect(screen, color, (WIDTH - 250, y_offset, 15, 15))
            legend_text = font.render(behavior, True, BLACK)
            screen.blit(legend_text, (WIDTH - 230, y_offset))
            y_offset += 25

        # 更新显示
        pygame.display.flip()
        clock.tick(60)

    # 退出pygame
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()