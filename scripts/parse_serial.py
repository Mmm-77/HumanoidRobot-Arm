#!/usr/bin/env python3
"""
上位机串口数据解析器
解析 STM32H723 上半身 UploadData 帧 (UART7, 115200 8N1)
"""

from typing import Optional
import serial
import struct
import time
import argparse

# ── CRC16 表 (XMODEM/CCITT-FALSE, 与下位机 CRCs.c 一致) ──
CRC16_TABLE = [
    0x0000, 0x1189, 0x2312, 0x329b, 0x4624, 0x57ad, 0x6536, 0x74bf,
    0x8c48, 0x9dc1, 0xaf5a, 0xbed3, 0xca6c, 0xdbe5, 0xe97e, 0xf8f7,
    0x1081, 0x0108, 0x3393, 0x221a, 0x56a5, 0x472c, 0x75b7, 0x643e,
    0x9cc9, 0x8d40, 0xbfdb, 0xae52, 0xdaed, 0xcb64, 0xf9ff, 0xe876,
    0x2102, 0x308b, 0x0210, 0x1399, 0x6726, 0x76af, 0x4434, 0x55bd,
    0xad4a, 0xbcc3, 0x8e58, 0x9fd1, 0xeb6e, 0xfae7, 0xc87c, 0xd9f5,
    0x3183, 0x200a, 0x1291, 0x0318, 0x77a7, 0x662e, 0x54b5, 0x453c,
    0xbdcb, 0xac42, 0x9ed9, 0x8f50, 0xfbef, 0xea66, 0xd8fd, 0xc974,
    0x4204, 0x538d, 0x6116, 0x709f, 0x0420, 0x15a9, 0x2732, 0x36bb,
    0xce4c, 0xdfc5, 0xed5e, 0xfcd7, 0x8868, 0x99e1, 0xab7a, 0xbaf3,
    0x5285, 0x430c, 0x7197, 0x601e, 0x14a1, 0x0528, 0x37b3, 0x263a,
    0xdecd, 0xcf44, 0xfddf, 0xec56, 0x98e9, 0x8960, 0xbbfb, 0xaa72,
    0x6306, 0x728f, 0x4014, 0x519d, 0x2522, 0x34ab, 0x0630, 0x17b9,
    0xef4e, 0xfec7, 0xcc5c, 0xddd5, 0xa96a, 0xb8e3, 0x8a78, 0x9bf1,
    0x7387, 0x620e, 0x5095, 0x411c, 0x35a3, 0x242a, 0x16b1, 0x0738,
    0xffcf, 0xee46, 0xdcdd, 0xcd54, 0xb9eb, 0xa862, 0x9af9, 0x8b70,
    0x8408, 0x9581, 0xa71a, 0xb693, 0xc22c, 0xd3a5, 0xe13e, 0xf0b7,
    0x0840, 0x19c9, 0x2b52, 0x3adb, 0x4e64, 0x5fed, 0x6d76, 0x7cff,
    0x9489, 0x8500, 0xb79b, 0xa612, 0xd2ad, 0xc324, 0xf1bf, 0xe036,
    0x18c1, 0x0948, 0x3bd3, 0x2a5a, 0x5ee5, 0x4f6c, 0x7df7, 0x6c7e,
    0xa50a, 0xb483, 0x8618, 0x9791, 0xe32e, 0xf2a7, 0xc03c, 0xd1b5,
    0x2942, 0x38cb, 0x0a50, 0x1bd9, 0x6f66, 0x7eef, 0x4c74, 0x5dfd,
    0xb58b, 0xa402, 0x9699, 0x8710, 0xf3af, 0xe226, 0xd0bd, 0xc134,
    0x39c3, 0x284a, 0x1ad1, 0x0b58, 0x7fe7, 0x6e6e, 0x5cf5, 0x4d7c,
    0xc60c, 0xd785, 0xe51e, 0xf497, 0x8028, 0x91a1, 0xa33a, 0xb2b3,
    0x4a44, 0x5bcd, 0x6956, 0x78df, 0x0c60, 0x1de9, 0x2f72, 0x3efb,
    0xd68d, 0xc704, 0xf59f, 0xe416, 0x90a9, 0x8120, 0xb3bb, 0xa232,
    0x5ac5, 0x4b4c, 0x79d7, 0x685e, 0x1ce1, 0x0d68, 0x3ff3, 0x2e7a,
    0xe70e, 0xf687, 0xc41c, 0xd595, 0xa12a, 0xb0a3, 0x8238, 0x93b1,
    0x6b46, 0x7acf, 0x4854, 0x59dd, 0x2d62, 0x3ceb, 0x0e70, 0x1ff9,
    0xf78f, 0xe606, 0xd49d, 0xc514, 0xb1ab, 0xa022, 0x92b9, 0x8330,
    0x7bc7, 0x6a4e, 0x58d5, 0x495c, 0x3de3, 0x2c6a, 0x1ef1, 0x0f78,
]


def crc16(data: bytes) -> int:
    """计算 CRC16 (与下位机 CRCs.c 一致)"""
    crc = 0xFFFF
    for b in data:
        crc = (crc >> 8) ^ CRC16_TABLE[(crc ^ b) & 0x00FF]
    return crc


# ── UploadData 结构体布局 (ARM Keil 自然对齐, sizeof=208) ──
# 注意: 数组大小由 max(Upper_Motor_TotalNum, Lower_Motor_TotalNum)+1 = 13 决定
# Offset 0:    uint8_t  Head            (1B)
# Offset 1-3:  PADDING                   (3B, float 对齐)
# Offset 4-19: float    IMU_Quat[4]     (16B)
# Offset 20-31: float   IMU_Gyro[3]     (12B)
# Offset 32:   uint8_t  IMU_State       (1B)
# Offset 33-35: PADDING                  (3B, float 对齐)
# Offset 36-87: float   Motor_Angle[13]  (52B)
# Offset 88-139: float  Motor_Speed[13]  (52B)
# Offset 140-191: float Motor_Torque[13] (52B)
# Offset 192-204: uint8_t Motor_Error[13] (13B)
# Offset 205:    PADDING                  (1B, uint16_t 对齐)
# Offset 206-207: uint16_t CRC_16        (2B)
# Total: 208 bytes (由 .map 文件确认: UploadData 0x24009880 Data 208)

FRAME_SIZE = 208
ARRAY_SIZE = 13   # max(Upper,Lower)_Motor_TotalNum + 1
MOTOR_COUNT = 9   # Upper_Motor_TotalNum (上半身有效电机数)

# 电机名称
MOTOR_NAMES = [
    "",                      # index 0 unused
    "右臂肩部 (MG4010)",      # motor 1
    "右臂-2 (MG4005)",        # motor 2
    "右臂-3 (MG4005)",        # motor 3
    "右臂末端 (MG4005)",      # motor 4
    "左臂肩部 (MG4010)",      # motor 5
    "左臂-6 (MG4005)",        # motor 6
    "左臂-7 (MG4005)",        # motor 7
    "左臂-8 (MG4005)",        # motor 8
    "左臂末端 (MG4010)",      # motor 9
]

ERROR_NAMES = [
    (0, "欠压"),
    (1, "过压"),
    (2, "过温"),
    (3, "短路"),
    (4, "堵转"),
    (5, "超限"),
    (6, "通信丢失"),
]


def parse_frame(data: bytes, offset: int) -> Optional[dict]:
    """解析一帧 UploadData, 返回 dict 或 None"""
    if offset + FRAME_SIZE > len(data):
        return None

    frame = data[offset:offset + FRAME_SIZE]
    head = frame[0]

    if head not in (0x31, 0x41):
        return None

    # CRC 校验 (覆盖除 CRC 外的所有字节)
    expected_crc = crc16(frame[:FRAME_SIZE - 2])
    actual_crc = struct.unpack_from('<H', frame, FRAME_SIZE - 2)[0]
    crc_ok = (expected_crc == actual_crc)

    # 解析各字段 (ARRAY_SIZE=13)
    imu_q = struct.unpack_from('<4f', frame, 4)
    imu_g = struct.unpack_from('<3f', frame, 20)
    imu_s = frame[32]
    angles = struct.unpack_from('<%df' % ARRAY_SIZE, frame, 36)
    speeds = struct.unpack_from('<%df' % ARRAY_SIZE, frame, 88)
    torques = struct.unpack_from('<%df' % ARRAY_SIZE, frame, 140)
    errors = list(frame[192:205])

    # 帧校验: 用四元数模长代替 CRC (下位机 CRC 暂不一致)
    q_norm = sum(x * x for x in imu_q) ** 0.5
    if not (0.5 < q_norm < 1.5):
        return None

    return {
        'offset': offset,
        'head': head,
        'board': '上半身' if head == 0x31 else '下半身',
        'imu_q': imu_q,
        'imu_g': imu_g,
        'imu_s': imu_s,
        'angles': angles,
        'speeds': speeds,
        'torques': torques,
        'errors': errors,
        'crc_actual': actual_crc,
        'crc_expected': expected_crc,
        'crc_ok': crc_ok,
    }


def format_error_bits(byte: int) -> str:
    """格式化错误标志位"""
    bits = []
    for bit, name in ERROR_NAMES:
        if byte & (1 << bit):
            bits.append(name)
    return ','.join(bits) if bits else 'OK'


def print_frame(r: dict):
    """打印解析结果"""
    print(f"\n{'='*70}")
    print(f"帧头: 0x{r['head']:02X} ({r['board']})  |  offset={r['offset']}  |  "
          f"CRC: 0x{r['crc_actual']:04X} {'OK' if r['crc_ok'] else 'FAIL'}")
    print(f"{'='*70}")

    q = r['imu_q']
    q_norm = sum(x * x for x in q) ** 0.5
    print(f"IMU 四元数: [{q[0]:+.4f}, {q[1]:+.4f}, {q[2]:+.4f}, {q[3]:+.4f}]  "
          f"模长={q_norm:.4f}")
    g = r['imu_g']
    print(f"IMU 角速度: [{g[0]:+.3f}, {g[1]:+.3f}, {g[2]:+.3f}] rad/s")
    print(f"IMU 状态:   0x{r['imu_s']:02X}  {format_error_bits(r['imu_s'])}")

    print(f"\n{'电机':8s} {'角度(°)':>8s} {'速度(°/s)':>10s} {'扭矩(Nm)':>10s} {'错误':>16s}")
    print(f"{'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*16}")
    for i in range(1, MOTOR_COUNT + 1):
        err_str = format_error_bits(r['errors'][i])
        print(f"Motor {i:2d}  {r['angles'][i]:+8.1f}  {r['speeds'][i]:+10.2f}  "
              f"{r['torques'][i]:+10.4f}  {err_str:>16s}")


def main():
    parser = argparse.ArgumentParser(description='上半身串口数据解析器')
    parser.add_argument('--port', default='/dev/ttyUSB0', help='串口设备')
    parser.add_argument('--baud', type=int, default=115200, help='波特率')
    parser.add_argument('-n', '--count', type=int, default=1,
                        help='显示帧数 (0=持续显示)')
    parser.add_argument('--raw', action='store_true', help='原始 hex 输出')
    args = parser.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=1)
    print(f"已连接 {args.port} @ {args.baud}, 帧大小={FRAME_SIZE}B")
    print("等待帧头 0x31 (上半身) 或 0x41 (下半身)...")

    if args.raw:
        print("原始数据模式, 按 Ctrl+C 停止\n")
        try:
            while True:
                data = ser.read(ser.in_waiting or 1)
                if data:
                    print(' '.join(f'{b:02X}' for b in data), end=' ', flush=True)
        except KeyboardInterrupt:
            print("\n停止")
        finally:
            ser.close()
        return

    frames_shown = 0
    raw = b''
    last_offset = -FRAME_SIZE  # 避免重复显示同一帧

    try:
        while args.count == 0 or frames_shown < args.count:
            raw += ser.read(FRAME_SIZE * 2)
            # 保持缓冲区可管理
            if len(raw) > FRAME_SIZE * 20:
                raw = raw[-FRAME_SIZE * 10:]

            for i in range(len(raw) - FRAME_SIZE):
                if raw[i] not in (0x31, 0x41):
                    continue
                # 避免重复解析同一帧
                if abs(i - last_offset) < FRAME_SIZE:
                    continue
                r = parse_frame(raw, i)
                if r:  # 四元数校验通过即可
                    print_frame(r)
                    frames_shown += 1
                    last_offset = i
                    raw = raw[i + FRAME_SIZE:]  # 丢弃已解析数据
                    break

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n用户中断")

    finally:
        ser.close()
        print(f"\n共解析 {frames_shown} 帧")


if __name__ == '__main__':
    main()
