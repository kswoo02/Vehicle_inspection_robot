# Mobile Vehicle Checkpoint Robot System

이동형 차량 검문 로봇 시스템

## 1. 프로젝트 목표

- 로봇을 활용한 차량 내부 검사
- 검사 로봇과 바구니 운반 로봇의 협업
- 모바일 웹을 통한 로봇 관제
- ROS2 기반 로봇 및 관제 시스템 통신

## 2. 시스템 구성

### PC 1 — Simulation

- Isaac Sim Standalone
- 차량 검문소 시뮬레이션
- Robot 1: 차량 내부 검사
- Robot 2: Robot 1 추종 및 바구니 운반
- 센서 및 카메라
- ROS2 Bridge

### PC 2 — Control

- ROS2 통신
- 웹 백엔드 서버
- 모바일 웹 프론트엔드
- 로봇 상태 확인 및 제어 명령 전달

## 3. 디렉토리 구조

| Directory | Description |
|---|---|
| pc1_simulation/ | Isaac Sim 및 로봇 시뮬레이션 |
| pc2_control/ | ROS2 및 모바일 관제 |
| shared/ | 공통 인터페이스 및 설정 |
| docs/ | 시스템 설계 및 협업 문서 |

## 4. 개발 규칙

- PC별로 실행 환경을 분리한다.
- 기능별로 Python 코드를 모듈화한다.
- 파일 및 디렉토리 이름은 소문자와 언더바를 사용한다.
- 다른 팀원의 담당 코드를 수정할 경우 사전에 협의한다.
- 공통 통신 규칙은 문서화한다.

## 5. 기술 스택

- Isaac Sim
- Python
- ROS2
- Web
- Git / GitHub

## 6. 개발 상태

현재 프로젝트 초기 설계 및 개발 환경 구축 단계입니다.
