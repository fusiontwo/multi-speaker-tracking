# Open-Q 8550CS 연결 및 AP·aDSP 확인

보드의 OS와 접속 방식을 먼저 확인한다. 이 PC에서는 시스템 ADB가 없으면
`~/.cache/qcs8550/adb`를 사용한다. 다른 PC에서는 Android Platform Tools의
`adb`를 PATH에 두거나 `ADB` 환경 변수로 경로를 지정한다.

## 연결

- 유선 LAN으로 ADB를 쓰려면 보드의 `adbd`가 TCP 연결을 받고 있어야 한다.
  신뢰하는 사설망에서 보드의 Ethernet IP와 설정된 포트를 확인한다.
  아래 5555는 예시다. Android의 페어링 포트와 접속 포트는 다를 수 있다.
- USB ADB는 USB 디버깅을 활성화하고 보드에서 이 PC의 연결을 허용한다.
- SSH가 활성화된 Linux 이미지라면 `--ssh 사용자@보드주소`를 사용한다.

```bash
./board --connect BOARD_IP:5555 status
./board --serial BOARD_IP:5555 wake
./board --serial BOARD_IP:5555 mirror
./board --serial BOARD_IP:5555 ap 2
./board --serial BOARD_IP:5555 mixers 0
```

`BOARD_IP:5555`는 확인한 주소와 포트로 바꾼다. ADB 장치가 하나만 연결되어
있으면 `./board status`, `./board ap`처럼 대상 지정을 생략할 수 있다.
보드 모델과 OS가 맞는지 먼저 확인한다.

- `status`는 AP 정보, 읽을 수 있는 remoteproc 상태, FastRPC 노드, ALSA 카드와 PCM 목록을 표시한다.
- `wake`는 Android에 화면 깨우기 키를 보낸다. 전원 버튼처럼 켜진 화면을 다시 끄지 않는다.
- `mirror`는 PC에서 scrcpy로 Android 기본 화면을 보고 조작한다. 클립보드 자동 동기화는 끈다.
  이 창은 ADB를 통해 동작하며 보드 USB-C의 DP 출력과 독립적이다. 이 PC에서는
  `~/.cache/qcs8550/mirror`의 scrcpy를 사용하고 다른 PC에서는 PATH의 scrcpy를 사용한다.
- `ap [0-7]`은 원격 셸에서 1부터 1000까지의 합을 검산한다. 번호를 주면
  `taskset`으로 이 테스트 프로세스에만 코어를 지정한다. 온라인 코어 중에도
  현재 스케줄링 정책상 고정할 수 없는 코어가 있다. 이때는 번호를 빼고 실행한다.
- `mixers [카드번호]`는 기본 카드 0 또는 지정한 카드의 컨트롤을 조회한다. 녹음이나 설정 변경은 하지 않는다.

## AP에서 aDSP FastRPC 기능 조회

이 PC에서 빌드한 두 파일 중 보드 OS에 맞는 하나를 사용한다.

```bash
# Android 13, ARM64
./board --serial BOARD_IP:5555 adsp ~/.cache/qcs8550/probe-android
# Linux, ARM64 glibc
./board --ssh USER@BOARD_IP adsp ~/.cache/qcs8550/probe-linux
```

`adsp`는 지정한 실행 파일을 보드의 임시 디렉터리로 전송하고 실행 후 삭제한다.
AP에서 `libadsprpc`를 통해 aDSP 도메인의 `DOMAIN_SUPPORT`와 `ARCH_VER`를 조회한다.
성공해도 임의 DSP 모듈 로드 권한이나 오디오 처리 실행 여부는 별도 검증해야 한다.
실패하면 라이브러리 경로, 셸 권한, BSP의 FastRPC 지원을 확인한다.

다시 빌드할 때는 [Qualcomm FastRPC의 remote.h](https://github.com/qualcomm/fastrpc/blob/development/inc/remote.h)가 있는 디렉터리를
`FASTRPC_INC`에 지정한다. 이 PC에는 `$HOME/.cache/qcs8550`에 헤더를 받았다.
아래는 표준 Android NDK 또는 Linux 크로스 컴파일러를 사용할 때의 예시다.

```bash
export FASTRPC_INC="$HOME/.cache/qcs8550"
"$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android33-clang" \
  -O2 -I"$FASTRPC_INC" adsp_probe.c -ldl -o probe-android
aarch64-linux-gnu-gcc -O2 -I"$FASTRPC_INC" adsp_probe.c -ldl -o probe-linux
```
