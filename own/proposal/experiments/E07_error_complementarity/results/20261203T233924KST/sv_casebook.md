# 공간·음성 공동 실패 13개

정답·문맥은 사후 사례 분석용이다. 표적별 원 후보 방향·cosine 전체와 과거 전사 원문은 sv_cases.json에 저장했다. LLM의 화자별 확률은 기록되지 않았다. 음성·공간 margin의 단위는 각각 cosine과 도이다.

## MTG_30917 · u0122

정답 D · Qwen E · Astra E · Spatial C · Acoustic E · 0.59초

표적 원문 · `<UNKNOWN/>`

직전 원문 · `I have nothing to lose.`

표적 DOA 51.0°, 정답 화자 등록 방향 24.0°, 공간 margin 16.67°, 음성 margin 0.054. 표적 전사는 인식불가 태그 하나다. 앞 발화와 예시가 유일한 텍스트 단서다.

## MTG_32003 · u0267

정답 B · Qwen A · Astra A · Spatial D · Acoustic C · 0.38초

표적 원문 · `<ST/> um <ST/>`

직전 원문 · `That they uh <ST/>`

표적 DOA 82.0°, 정답 화자 등록 방향 271.9°, 공간 margin 14.33°, 음성 margin 0.090. 머뭇거림 um만 포함한다. 이 회의에서 다음 공동 실패와 같은 S/V 오답 쌍이 반복된다.

## MTG_32003 · u0271

정답 B · Qwen A · Astra B · Spatial D · Acoustic C · 0.58초

표적 원문 · `<ST/> uh there <ST/>`

직전 원문 · `The public uh things are not <ST/>`

표적 DOA 82.0°, 정답 화자 등록 방향 271.9°, 공간 margin 14.33°, 음성 margin 0.013. Astra만 맞혔다. 잘린 구문과 낮은 음성 점수 차가 관찰되며 텍스트만으로 화자가 특정되는지는 불명확하다.

## MTG_32062 · u0044

정답 C · Qwen C · Astra C · Spatial A · Acoustic A · 0.52초

표적 원문 · `OK.`

직전 원문 · `<ST/> uh tomorrow meet with <PName> Beth </PName> and really talk about this <PName> Sarah </PName> , because this is a very important point.`

표적 DOA 61.0°, 정답 화자 등록 방향 32.1°, 공간 margin 20.91°, 음성 margin 0.049. 두 LLM이 짧은 동의 응답을 맞혔다. 앞 문장에 언급된 이름은 발화자의 신원과 다를 수 있다.

## MTG_32073 · u0217

정답 B · Qwen C · Astra A · Spatial A · Acoustic A · 0.71초

표적 원문 · `<UNKNOWN/>`

직전 원문 · `<UNKNOWN/>`

표적 DOA 197.0°, 정답 화자 등록 방향 252.1°, 공간 margin 15.00°, 음성 margin 0.120. 표적과 바로 앞 전사 모두 인식불가 태그다. 텍스트의 직접 화자 단서가 관측되지 않는다.

## MTG_32084 · u0121

정답 E · Qwen A · Astra A · Spatial A · Acoustic A · 0.71초

표적 원문 · `<FILLlaugh/>`

직전 원문 · `No.`

표적 DOA 69.0°, 정답 화자 등록 방향 158.7°, 공간 margin 59.69°, 음성 margin 0.220. 웃음 태그만 남은 발화에서 네 모델이 같은 오답을 냈다. 큰 공간 margin도 오분류를 막지 못했다.

## MTG_32311 · u0127

정답 C · Qwen B · Astra A · Spatial B · Acoustic A · 0.46초

표적 원문 · `Yeah.`

직전 원문 · `Hundred percent.`

표적 DOA 130.0°, 정답 화자 등록 방향 345.3°, 공간 margin 60.67°, 음성 margin 0.021. Yeah가 동의 문장 뒤에 온다. S/V가 서로 다른 오답을 내고 음성 1–2위 차가 작다.

## MTG_32345 · u0008

정답 D · Qwen D · Astra D · Spatial B · Acoustic B · 3.38초

표적 원문 · `<ST/> helping the farmers decide where to place their booth, things like that, not <ST/>`

직전 원문 · `<ST/> different kind of booths, and help them design their booth to make it more interesting to the eye, or maybe we can do something like um <ST/>`

표적 DOA 204.0°, 정답 화자 등록 방향 177.7°, 공간 margin 0.33°, 음성 margin 0.015. 앞 화제인 부스 기획을 이어가는 긴 발화다. 두 LLM이 맞혔고 공간·음성의 1–2위 차가 모두 작다. 주제 연속성은 가능한 단서다.

## MTG_32345 · u0025

정답 D · Qwen A · Astra A · Spatial B · Acoustic B · 3.12초

표적 원문 · `So I think it's something that we can talk about maybe if everyone can <ST/>`

직전 원문 · `<ST/> kids with you, asking for things and doing things while you're trying to buy produce home.`

표적 DOA 208.0°, 정답 화자 등록 방향 177.7°, 공간 margin 0.33°, 음성 margin 0.019. 같은 회의·정답 화자의 긴 발화에서 S/V 오답과 작은 margin이 반복되지만 이번에는 두 LLM도 틀렸다.

## MTG_30835 · u0071

정답 C · Qwen D · Astra D · Spatial A · Acoustic A · 0.53초

표적 원문 · `Um <ST/>`

직전 원문 · `And then you eat octopus after that?`

표적 DOA 219.0°, 정답 화자 등록 방향 221.0°, 공간 margin 1.33°, 음성 margin 0.032. 질문 뒤에 짧은 머뭇거림이 온다. 앞선 발화의 전사로 응답 화자를 특정하기 어렵다.

## MTG_30835 · u0074

정답 C · Qwen D · Astra A · Spatial A · Acoustic D · 0.67초

표적 원문 · `<FILLlaugh/>`

직전 원문 · `Probably not.`

표적 DOA 207.0°, 정답 화자 등록 방향 221.0°, 공간 margin 1.33°, 음성 margin 0.050. 같은 화자의 웃음 태그 발화에서 Spatial 오답이 반복되고 음성의 오답 후보는 직전 사례와 달라진다.

## MTG_31045 · u0114

정답 E · Qwen E · Astra E · Spatial D · Acoustic C · 0.56초

표적 원문 · `Yeah.`

직전 원문 · `For sure.`

표적 DOA 22.0°, 정답 화자 등록 방향 231.3°, 공간 margin 4.67°, 음성 margin 0.061. 짧은 동의 Yeah에서 두 LLM이 맞혔다. 의미 내용이 적어 우연 적중 가능성을 배제할 수 없다.

## MTG_31059 · u0082

정답 B · Qwen A · Astra B · Spatial C · Acoustic C · 0.41초

표적 원문 · `So <ST/>`

직전 원문 · `Thank you.`

표적 DOA 228.0°, 정답 화자 등록 방향 326.7°, 공간 margin 0.64°, 음성 margin 0.050. Astra만 맞혔다. 표적은 잘린 So이며 공간 후보의 1–2위 방향 차이가 1° 미만이다.
