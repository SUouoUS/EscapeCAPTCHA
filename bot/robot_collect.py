#!/usr/bin/env python3
"""bot/robot_collect.py

로봇 자동화 행동을 수집하고 CSV로 저장합니다.

사용법 예시:
  python bot\robot_collect.py --url http://localhost:8000/index.html \
      --output ../dataset/raw/robot_log.csv \
      --input-selector '#username' --text 'robot01' \
      --click-selector '#start-button' --headless
"""

import argparse
import csv
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

try:
    from selenium import webdriver
    from selenium.common.exceptions import TimeoutException
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.chrome.service import Service as ChromeService
    from selenium.webdriver.edge.service import Service as EdgeService
except ImportError:
    print('selenium 패키지가 필요합니다. pip install selenium')
    sys.exit(1)

try:
    from webdriver_manager.chrome import ChromeDriverManager
    from webdriver_manager.microsoft import EdgeChromiumDriverManager
except ImportError:
    ChromeDriverManager = None  # type: ignore
    EdgeChromiumDriverManager = None  # type: ignore


def now_ms() -> int:
    return int(time.time() * 1000)


def ensure_directory(path: str) -> None:
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


class RobotLogger:
    def __init__(self, label: str = 'robot'):
        self.label = label
        self.events: List[Dict[str, Any]] = []
        self.last_x: Optional[float] = None
        self.last_y: Optional[float] = None
        self.last_time: Optional[int] = None

    def record(self, action: str, x: float, y: float, target: str, duration_ms: int = 0, extra: str = '') -> None:
        timestamp = now_ms()
        delta_x = 0.0
        delta_y = 0.0
        delta_t = 0
        velocity = 0.0

        if self.last_x is not None and self.last_y is not None and self.last_time is not None:
            delta_x = x - self.last_x
            delta_y = y - self.last_y
            delta_t = max(timestamp - self.last_time, 1)
            distance = math.hypot(delta_x, delta_y)
            velocity = distance / delta_t

        self.events.append({
            'timestamp_ms': timestamp,
            'action': action,
            'target': target,
            'page_x': round(x, 2),
            'page_y': round(y, 2),
            'duration_ms': duration_ms,
            'delta_x': round(delta_x, 2),
            'delta_y': round(delta_y, 2),
            'velocity': round(velocity, 4),
            'extra': extra,
            'label': self.label,
        })

        self.last_x = x
        self.last_y = y
        self.last_time = timestamp

    def save_csv(self, path: str) -> None:
        ensure_directory(path)
        with open(path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = [
                'timestamp_ms', 'action', 'target', 'page_x', 'page_y',
                'duration_ms', 'delta_x', 'delta_y', 'velocity', 'extra', 'label',
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.events)

        print(f'로봇 로그 저장 완료: {path} ({len(self.events)} 레코드)')


def build_driver(browser: str, headless: bool) -> webdriver.Remote:
    if browser == 'edge':
        options = webdriver.EdgeOptions()
        if headless:
            options.add_argument('--headless=new')
            options.add_argument('--disable-gpu')
        options.add_argument('--disable-blink-features=AutomationControlled')
        if EdgeChromiumDriverManager is not None:
            service = EdgeService(EdgeChromiumDriverManager().install())
        else:
            service = EdgeService()
        return webdriver.Edge(service=service, options=options)

    options = ChromeOptions()
    if headless:
        options.add_argument('--headless=new')
        options.add_argument('--disable-gpu')
    options.add_argument('--disable-blink-features=AutomationControlled')
    options.add_argument('--disable-infobars')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--no-sandbox')
    options.add_argument('--window-size=1280,960')
    if ChromeDriverManager is not None:
        service = ChromeService(ChromeDriverManager().install())
    else:
        service = ChromeService()
    return webdriver.Chrome(service=service, options=options)


def bounded_point(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def move_mouse_linear(
    driver: webdriver.Remote,
    actions: ActionChains,
    logger: RobotLogger,
    target_x: float,
    target_y: float,
    duration: float = 0.30,
    steps: int = 10,
) -> None:
    body = driver.find_element(By.TAG_NAME, 'body')
    if logger.last_x is None or logger.last_y is None:
        current_x = 20.0
        current_y = 20.0
    else:
        current_x = logger.last_x
        current_y = logger.last_y

    delta_x = target_x - current_x
    delta_y = target_y - current_y
    step_delay = duration / max(steps, 1)

    for step in range(1, steps + 1):
        x = current_x + delta_x * (step / steps)
        y = current_y + delta_y * (step / steps)
        actions.move_to_element_with_offset(body, int(x), int(y)).perform()
        logger.record('move', x, y, 'page', duration_ms=int(step_delay * 1000))
        time.sleep(step_delay)


def click_selector(
    driver: webdriver.Remote,
    actions: ActionChains,
    logger: RobotLogger,
    selector: str,
    wait: int = 10,
) -> None:
    element = WebDriverWait(driver, wait).until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
    rect = driver.execute_script('return arguments[0].getBoundingClientRect();', element)
    x = rect['left'] + rect['width'] / 2
    y = rect['top'] + rect['height'] / 2
    move_mouse_linear(driver, actions, logger, x, y, duration=0.20, steps=6)
    actions.click(element).perform()
    logger.record('click', x, y, selector, duration_ms=50)
    time.sleep(0.15)


def type_text(
    driver: webdriver.Remote,
    actions: ActionChains,
    logger: RobotLogger,
    selector: str,
    text: str,
    delay: float = 0.05,
    wait: int = 10,
) -> None:
    element = WebDriverWait(driver, wait).until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
    rect = driver.execute_script('return arguments[0].getBoundingClientRect();', element)
    x = rect['left'] + rect['width'] / 2
    y = rect['top'] + rect['height'] / 2
    move_mouse_linear(driver, actions, logger, x, y, duration=0.25, steps=7)
    actions.click(element).perform()
    logger.record('click', x, y, selector, duration_ms=50)
    time.sleep(0.15)

    for char in text:
        element.send_keys(char)
        logger.record('keypress', x, y, selector, duration_ms=int(delay * 1000), extra=char)
        time.sleep(delay)


def scroll_page(driver: webdriver.Remote, logger: RobotLogger, steps: int = 3) -> None:
    body = driver.find_element(By.TAG_NAME, 'body')
    for i in range(steps):
        driver.execute_script('window.scrollBy(0, 200);')
        time.sleep(0.10)
        logger.record('scroll', 0.0, float(i * 200), 'page', duration_ms=100)


def collect_robot_data(args: argparse.Namespace) -> None:
    driver = build_driver(args.browser, args.headless)
    logger = RobotLogger(label='robot')
    actions = ActionChains(driver)

    try:
        driver.get(args.url)
        time.sleep(1.2)

        if args.scroll:
            scroll_page(driver, logger, steps=4)

        if args.input_selector and args.text is not None:
            type_text(driver, actions, logger, args.input_selector, args.text, delay=args.type_delay)

        if args.click_selector:
            click_selector(driver, actions, logger, args.click_selector)

        if args.extra_click_selector:
            click_selector(driver, actions, logger, args.extra_click_selector)

        if not args.click_selector and not args.input_selector:
            body = driver.find_element(By.TAG_NAME, 'body')
            rect = driver.execute_script('return document.body.getBoundingClientRect();')
            width = max(int(rect['width']) - 50, 100)
            height = max(int(rect['height']) - 50, 100)
            for x, y in [(width * 0.25, height * 0.25), (width * 0.75, height * 0.25), (width * 0.75, height * 0.75)]:
                move_mouse_linear(driver, actions, logger, x, y, duration=0.25, steps=6)
                actions.click(body).perform()
                logger.record('click', x, y, 'page', duration_ms=40)
                time.sleep(0.15)

        logger.save_csv(args.output)
    except TimeoutException as exc:
        print('요소를 찾는 동안 시간이 초과되었습니다:', exc)
    finally:
        driver.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='로봇 데이터 수집 자동화 스크립트')
    parser.add_argument('--url', required=True, help='수집할 페이지 URL 또는 file:// 경로')
    parser.add_argument('--output', default='../dataset/raw/robot_log.csv', help='저장할 CSV 경로')
    parser.add_argument('--browser', choices=['chrome', 'edge'], default='chrome', help='사용할 브라우저 드라이버')
    parser.add_argument('--headless', action='store_true', help='헤드리스 모드로 실행')
    parser.add_argument('--scroll', action='store_true', help='페이지 스크롤 동작 추가')
    parser.add_argument('--input-selector', help='입력할 요소 CSS 선택자')
    parser.add_argument('--text', help='입력할 문자열')
    parser.add_argument('--click-selector', help='클릭할 요소 CSS 선택자')
    parser.add_argument('--extra-click-selector', help='추가로 클릭할 요소 CSS 선택자')
    parser.add_argument('--type-delay', type=float, default=0.05, help='키 입력 간 지연 시간(초)')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collect_robot_data(args)


if __name__ == '__main__':
    main()
