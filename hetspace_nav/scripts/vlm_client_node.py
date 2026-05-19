#!/usr/bin/env python3
"""ROS 2 service shim around the remote SpaceOm/Qwen VLM HTTP server.

Mirrors `VLM/spaceom_http.py` from the HetSpace sim — same `/simple_image_chat`
and `/cot2` endpoints, same payload shape — so the dev-machine server doesn't
need any changes to be driven from the robot.

Why a service (not a topic): VLM calls are request/response with ~1–3 s
latency, and the orchestrator must block on the answer before deciding the
next action. A topic would lose the call/return correlation.

Reachability is checked once at startup; runtime errors are surfaced via the
service response (ok=false, error=<msg>) rather than crashing the node — the
orchestrator decides how to react (retry, skip-to-fallback, abort).
"""
from __future__ import annotations

import base64
import io
import json
import time
from urllib import error as urlerror
from urllib import request as urlrequest

import numpy as np
import rclpy
from cv_bridge import CvBridge
from PIL import Image as PILImage
from rclpy.node import Node

from hetspace_nav.srv import VLMQuery


class VLMClientNode(Node):
    def __init__(self):
        super().__init__('vlm_client_node')

        self.declare_parameters(namespace='', parameters=[
            ('base_url',         'http://192.168.50.185:8008'),
            ('timeout_s',        20.0),
            ('connect_check_s',  3.0),   # at-startup reachability ping
            ('jpeg_quality',     85),    # PNG was sim default; JPEG halves payload
            ('encode_format',    'JPEG'),
            ('service_name',     '/vlm/query'),
        ])
        p = self.get_parameter
        self.base_url = str(p('base_url').value).rstrip('/')
        self.timeout_s = float(p('timeout_s').value)
        self.connect_check_s = float(p('connect_check_s').value)
        self.jpeg_quality = int(p('jpeg_quality').value)
        self.encode_format = str(p('encode_format').value).upper()

        self.bridge = CvBridge()
        self.srv = self.create_service(
            VLMQuery, str(p('service_name').value), self._on_query)

        self._probe_server()
        self.get_logger().info(
            f"vlm_client ready | url={self.base_url} | service={p('service_name').value} "
            f"| timeout={self.timeout_s}s | encode={self.encode_format}")

    # ----------------------------- callbacks ------------------------------
    def _on_query(self, req: VLMQuery.Request, resp: VLMQuery.Response):
        t0 = time.time()
        try:
            img_b64 = self._encode_image(req.image)
        except Exception as e:
            resp.ok = False
            resp.error = f'image encode: {e}'
            resp.latency_s = time.time() - t0
            self.get_logger().error(resp.error)
            return resp

        if req.mode == VLMQuery.Request.MODE_SIMPLE:
            path = '/simple_image_chat'
            payload = {
                'user_prompt': req.user_prompt,
                'return_string_probabilities':
                    req.return_string_probabilities or None,
                'image_base64': img_b64,
            }
        elif req.mode == VLMQuery.Request.MODE_COT2:
            path = '/cot2'
            payload = {
                'user_prompt1': req.user_prompt,
                'user_prompt2': req.user_prompt2,
                'cot_pred1': req.cot_pred1,
                'return_string_probabilities':
                    req.return_string_probabilities or None,
                'image_base64': img_b64,
            }
        else:
            resp.ok = False
            resp.error = f'unknown mode {req.mode}'
            resp.latency_s = time.time() - t0
            return resp

        try:
            data = self._post_json(path, payload, timeout=self.timeout_s)
        except urlerror.URLError as e:
            resp.ok = False
            resp.error = f'http: {e.reason if hasattr(e, "reason") else e}'
            resp.latency_s = time.time() - t0
            self.get_logger().warn(resp.error)
            return resp
        except Exception as e:
            resp.ok = False
            resp.error = f'unexpected: {e}'
            resp.latency_s = time.time() - t0
            self.get_logger().error(resp.error)
            return resp

        scores = data.get('scores') or []
        # Server may return scores as None when no constraint requested.
        try:
            resp.scores = [float(s) for s in scores] if scores else []
        except Exception:
            resp.scores = []
        resp.response = str(data.get('response') or '')
        resp.ok = True
        resp.error = ''
        resp.latency_s = time.time() - t0
        self.get_logger().info(
            f"VLM ok mode={req.mode} lat={resp.latency_s:.2f}s "
            f"scores={['%.2f' % s for s in resp.scores]} "
            f"resp[:80]={resp.response[:80]!r}")
        return resp

    # ----------------------------- helpers --------------------------------
    def _encode_image(self, ros_img) -> str:
        cv = self.bridge.imgmsg_to_cv2(ros_img, desired_encoding='rgb8')
        # cv is HxWx3 uint8 RGB
        pil = PILImage.fromarray(np.ascontiguousarray(cv))
        buf = io.BytesIO()
        if self.encode_format == 'JPEG':
            pil.save(buf, format='JPEG', quality=self.jpeg_quality)
        else:
            pil.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode('utf-8')

    def _post_json(self, path: str, payload: dict, timeout: float) -> dict:
        url = f'{self.base_url}{path}'
        data = json.dumps(payload).encode('utf-8')
        req = urlrequest.Request(
            url, data=data, headers={'Content-Type': 'application/json'})
        with urlrequest.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))

    def _probe_server(self):
        # Don't fail node startup if the dev machine's VLM isn't up yet —
        # just log loudly. The orchestrator can still come up and we can
        # bring the VLM online later without restarting the robot.
        # HTTPError (4xx/5xx) still means the server is reachable — treat
        # anything that got an HTTP response as success.
        try:
            req = urlrequest.Request(self.base_url + '/', method='GET')
            with urlrequest.urlopen(req, timeout=self.connect_check_s):
                pass
            self.get_logger().info(f"VLM server reachable at {self.base_url}")
        except urlerror.HTTPError:
            self.get_logger().info(f"VLM server reachable at {self.base_url}")
        except Exception as e:
            self.get_logger().warn(
                f"VLM server NOT reachable at {self.base_url}: {e}. "
                f"Service will return ok=false until the server comes up.")


def main():
    rclpy.init()
    node = VLMClientNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
