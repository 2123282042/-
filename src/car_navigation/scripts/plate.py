#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
车牌识别服务
基于百度OCR API识别车牌号码
"""

import rospy
import cv2
import base64
import requests
import threading
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from car_navigation.srv import detect, detectResponse
from PIL import Image as PILImage, ImageDraw, ImageFont


class PlateService:
    """车牌识别服务类"""

    # 百度API配置
    API_KEY = "its3mzQaTjRmUP89IzsGCFyp"
    SECRET_KEY = "rpuNv876sg2i8Q2WGKpGmfvi12DYJJFB"
    TOKEN_URL = "https://aip.baidubce.com/oauth/2.0/token"
    PLATE_URL = "https://aip.baidubce.com/rest/2.0/ocr/v1/license_plate"

    # 字体配置
    FONT_FILE = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    FONT_SIZE = 30

    # 保存路径
    SAVE_PATH = '/home/ww/ww2_ws/src/car_navigation/scripts/pic/plate.jpg'

    def __init__(self):
        """初始化服务"""
        rospy.init_node('plate_recognition_service')

        self._bridge = CvBridge()
        self._latest_img = None
        self._img_lock = threading.Lock()

        # 注册服务
        self._service = rospy.Service('/recognize_plate', detect, self._handle_request)

        # 订阅图像
        self._img_sub = rospy.Subscriber("/image_raw", Image, self._img_callback)

        # 发布结果
        self._result_pub = rospy.Publisher("/recognized_image", Image, queue_size=1)

        # 获取令牌
        self._token = self._get_token()
        if not self._token:
            rospy.logerr("无法获取百度API令牌")
            rospy.signal_shutdown("API认证失败")
            return

        rospy.loginfo("车牌识别服务已启动")

    def _img_callback(self, msg):
        """图像回调"""
        try:
            cv_img = self._bridge.imgmsg_to_cv2(msg, "bgr8")
            with self._img_lock:
                self._latest_img = cv_img.copy()
        except Exception as e:
            rospy.logerr(f"图像转换错误: {str(e)}")

    def _get_token(self):
        """获取百度API令牌"""
        params = {
            "grant_type": "client_credentials",
            "client_id": self.API_KEY,
            "client_secret": self.SECRET_KEY
        }

        try:
            resp = requests.post(self.TOKEN_URL, params=params)
            resp.raise_for_status()
            return resp.json().get("access_token")
        except requests.exceptions.RequestException as e:
            rospy.logerr(f"令牌请求失败: {str(e)}")
            return None

    def _call_api(self, cv_img):
        """调用百度车牌识别API"""
        if cv_img is None:
            return None

        # 编码图像
        success, buffer = cv2.imencode('.jpg', cv_img)
        if not success:
            rospy.logerr("图像编码失败")
            return None

        img_base64 = base64.b64encode(buffer).decode('utf-8')

        # 请求API
        url = f"{self.PLATE_URL}?access_token={self._token}"
        headers = {'Content-Type': 'application/x-www-form-urlencoded'}
        data = {'image': img_base64}

        try:
            resp = requests.post(url, headers=headers, data=data)
            resp.raise_for_status()
            result = resp.json()

            if 'words_result' in result:
                return result
            else:
                error = result.get('error_msg', '未知错误')
                rospy.logwarn(f"API错误: {error}")
                return None

        except requests.exceptions.RequestException as e:
            rospy.logerr(f"API请求失败: {str(e)}")
            return None

    def _draw_result(self, cv_img, api_result):
        """在图像上绘制识别结果"""
        if not api_result or 'words_result' not in api_result:
            return cv_img, 'N/A'

        plate_data = api_result['words_result']
        plate_num = plate_data.get('number', 'N/A')

        # 获取坐标
        vertices = plate_data.get('vertexes_location', [])
        if len(vertices) < 4:
            rospy.logwarn("坐标信息不完整")
            return cv_img, plate_num

        # 转PIL图像
        pil_img = PILImage.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # 加载字体
        try:
            font = ImageFont.truetype(self.FONT_FILE, self.FONT_SIZE)
        except IOError:
            rospy.logwarn(f"字体加载失败: {self.FONT_FILE}")
            font = ImageFont.load_default()

        # 绘制边框
        points = [(v['x'], v['y']) for v in vertices]
        draw.polygon(points, outline=(0, 255, 0), width=3)

        # 绘制文字
        text_pos = (vertices[0]['x'], max(0, vertices[0]['y'] - 40))
        draw.text(text_pos, plate_num, font=font, fill=(0, 255, 0))

        # 转回OpenCV
        result_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return result_img, plate_num

    def _handle_request(self, req):
        """处理识别请求"""
        try:
            # 获取图像
            with self._img_lock:
                current_img = self._latest_img.copy() if self._latest_img is not None else None

            if current_img is None:
                rospy.logwarn("无可用图像")
                return detectResponse("ERROR: 无图像")

            # 调用API
            api_result = self._call_api(current_img)

            if api_result:
                # 绘制结果
                result_img, plate_num = self._draw_result(current_img, api_result)

                # 保存图像
                cv2.imwrite(self.SAVE_PATH, result_img)
                rospy.loginfo(f"图像已保存: {self.SAVE_PATH}")

                # 发布结果图像
                try:
                    result_msg = self._bridge.cv2_to_imgmsg(result_img, "bgr8")
                    self._result_pub.publish(result_msg)
                except Exception as e:
                    rospy.logwarn(f"结果图像发布失败: {str(e)}")

                # 返回车牌号
                if plate_num and plate_num != 'N/A':
                    return detectResponse(plate_num)
                else:
                    return detectResponse("识别失败")
            else:
                rospy.logwarn("API返回无效结果")
                return detectResponse("识别失败")

        except Exception as e:
            rospy.logerr(f"识别过程异常: {str(e)}")
            return detectResponse("ERROR: 异常")

    def run(self):
        """启动服务"""
        rospy.spin()


if __name__ == '__main__':
    try:
        service = PlateService()
        service.run()
    except rospy.ROSInterruptException:
        pass
