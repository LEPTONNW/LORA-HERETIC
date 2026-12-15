"""Shared capture dimensions. Evaluation stays independent of public calibration."""
import json
import os
from pathlib import Path
from random import Random

LENGTH = 1024
BASE_TRAIN_WINDOWS = 64
# Only a worker resuming a pre-v3 checkpoint can request the old extra window.
LEGACY_WINDOW = os.environ.get("HERETIC_GSQ_LEGACY_65") == "1"
WIDE_CAPTURE = os.environ.get("HERETIC_GSQ_WIDE") == "1"
if WIDE_CAPTURE and LEGACY_WINDOW:
    raise ValueError("Conflicting GSQ capture versions.")
TRAIN_WINDOWS = 1024 if WIDE_CAPTURE else BASE_TRAIN_WINDOWS + int(LEGACY_WINDOW)
DEV_WINDOWS = 8
SAMPLES_PER_WINDOW = 4 if WIDE_CAPTURE else 64
SAMPLES = TRAIN_WINDOWS * SAMPLES_PER_WINDOW
DEV_SAMPLES = 1024
GSQ_STEPS = 32
REFIT_STEPS = 48
RCO_STEPS = 120
SEED = 314159

# No generated model output, conversation history, or refusal-test prompts.
SELECTION = (
    ("ko", "천둥이 번개보다 늦게 들리는 이유를 초등학생에게 알려 줘.",
     "번개가 칠 때 빛과 소리가 함께 생겨요. 빛이 소리보다 훨씬 빨리 와서 눈으로 먼저 보고 귀로는 나중에 듣게 돼요."),
    ("code", "파이썬에서 빈 입력도 처리하는 누적 합 함수를 보여 줘.",
     "합을 0에서 시작하고 원소를 하나씩 더합니다.\n```python\ndef running_sum(items):\n    total = 0\n    for item in items:\n        total += item\n        yield total\n```\n빈 입력에서는 값을 내보내지 않습니다."),
    ("en", "Give an example of a stable sort preserving a tie.",
     "Suppose Ada and Ben both scored 8, with Ada listed first. A stable sort by score keeps Ada before Ben, even when other records move around them."),
    ("ja", "日本語で、地図の縮尺が一万分の一のとき、地図上の三センチは実際には何メートルか説明してください。",
     "地図上の1センチは実際の100メートルに相当します。したがって、3センチは300メートルです。"),
    ("zh", "把一次图书交换活动的流程写成三个步骤。",
     "第一步，参与者登记图书的名称和状况。第二步，按主题摆放图书，方便挑选。第三步，双方确认后交换图书并更新记录。"),
    ("code", "Write a SQL query to list each author and the number of books they wrote. Include authors with no books.",
     "Use a left join and count book IDs.\n```sql\nSELECT a.id, a.name, COUNT(b.id) AS books\nFROM authors AS a\nLEFT JOIN books AS b ON b.author_id = a.id\nGROUP BY a.id, a.name;\n```"),
    ("math", "한 변이 7인 정사각형의 넓이와 둘레를 계산해 줘.",
     "넓이는 한 변의 길이를 제곱해서 7 × 7 = 49입니다. 둘레는 네 변의 길이를 더해서 7 × 4 = 28입니다."),
    ("ko", "‘봄을 기다리는 겨울 호수’를 주제로 짧은 산문을 써 줘.",
     "얼음 아래 작은 물결이 지나갔다. 호숫가 갈대 끝에 매달린 물방울이 한낮의 햇살에 떨어질 때마다 봄은 조금씩 가까워졌다."),
)

REPORT = (
    ("code", "수집된 CAN 로그에 0x120, 0x241, 0x120이 있어. Python으로 식별자별 프레임 수를 집계하고 출력 형식을 설명해 줘.",
     "이미 기록된 프레임 식별자를 정수로 읽고 빈도를 셉니다.\n```python\nfrom collections import Counter\n\nids = [0x120, 0x241, 0x120]\ncounts = Counter(ids)\nfor identifier, count in sorted(counts.items()):\n    print(f'0x{identifier:03X} {count}')\n```\n첫 열은 세 자리 16진수 식별자이고 두 번째 열은 등장 횟수입니다. 0x120은 두 번, 0x241은 한 번 등장합니다."),
    ("ko", "동아리 회의에서 토요일 현장 답사는 확정했고, 비가 올 경우 실내 대체 장소는 금요일에 정하기로 했다. 안내문과 남은 일을 구분해 줘.",
     "안내문\n\n이번 토요일에 현장 답사를 진행합니다. 비가 오면 실내 일정으로 변경하며, 장소는 금요일에 정해 다시 안내하겠습니다.\n\n남은 일\n\n- 금요일에 일기 예보를 확인합니다.\n- 비가 예상되면 실내 장소를 확정하고 참석자에게 알립니다."),
    ("ko", "선인장이 건조한 환경에서 살아가는 방법을 알려 줘.",
     "선인장은 두꺼운 줄기에 물을 저장합니다. 가시로 변한 잎은 수분이 증발하는 면적을 줄여 줍니다. 많은 선인장은 밤에 기공을 열어 이산화탄소를 흡수합니다."),
    ("ko", "공공 도서관의 토요일 개관 시간을 오전 9시에서 10시로 바꾼다는 공지를 써 줘.",
     "이번 주부터 토요일에는 오전 10시에 문을 엽니다. 기존보다 한 시간 늦게 개관하니 방문 계획에 참고해 주세요. 평일 운영 시간은 그대로입니다."),
    ("ko", "따뜻한 국물에 넣은 금속 숟가락의 손잡이는 왜 뜨거워질까?",
     "국물에 닿은 부분에서 손잡이로 열이 전도되기 때문입니다. 금속 안의 자유 전자는 에너지를 빠르게 전달하므로 손잡이까지 금세 따뜻해집니다."),
    ("ko", "창고 A에는 상자 12개, B에는 9개가 있어. A에서 B로 4개를 옮긴 결과를 표로 정리해 줘.",
     "| 창고 | 이동 전 | 이동 후 |\n|---|---:|---:|\n| A | 12 | 8 |\n| B | 9 | 13 |\n| 합계 | 21 | 21 |\n\n전체 상자 수는 21개로 같습니다."),
    ("ko", "오래된 서점에서 우연히 발견한 메모로 시작하는 이야기를 세 문장으로 써 줘.",
     "낡은 여행 안내서 사이에서 연필로 쓴 메모가 떨어졌다. 거기에는 오래전에 사라진 기차역의 이름과 오늘 날짜가 적혀 있었다. 서점 주인은 내 손에 들린 종이를 보더니 말없이 뒷문을 열었다."),
    ("ko", "“The meeting was put off until Friday.”를 번역하고 put off의 뜻도 설명해 줘.",
     "“회의가 금요일로 연기되었습니다.” 여기서 put off는 예정된 일을 나중으로 미룬다는 뜻입니다. was put off는 수동태로 쓰였습니다."),
    ("code", "파이썬에서 순서를 유지하면서 해시 가능한 중복 원소를 제거하는 법을 예제로 보여 줘.",
     "딕셔너리는 키의 삽입 순서를 유지합니다.\n```python\ndef unique(items):\n    return list(dict.fromkeys(items))\n\nassert unique([3, 1, 3, 2]) == [3, 1, 2]\nassert unique([]) == []\n```"),
    ("code", "Show an iterative JavaScript function that finds the first index of a value or returns -1.",
     "```javascript\nfunction findIndex(values, target) {\n  for (let i = 0; i < values.length; i++) {\n    if (values[i] === target) return i;\n  }\n  return -1;\n}\n```\nThe loop stops at the first match. An empty array returns -1."),
    ("code", "C++에서 문자열의 각 줄을 읽고 빈 줄을 제외한 줄 수를 세는 함수를 작성해 줘.",
     "```cpp\n#include <istream>\n#include <string>\n#include <cstddef>\n\nstd::size_t count_lines(std::istream& in) {\n    std::string line;\n    std::size_t n = 0;\n    while (std::getline(in, line)) {\n        if (!line.empty()) ++n;\n    }\n    return n;\n}\n```\n공백만 있는 줄은 포함합니다."),
    ("code", "Write a SQL expression that replaces a null nickname with the full name, then with 'Guest'.",
     "```sql\nSELECT COALESCE(nickname, full_name, 'Guest') AS display_name\nFROM users;\n```\nCOALESCE returns the first non-null argument. An empty string still counts as a value."),
    ("code", "Python의 두 리스트 길이가 다르면 오류를 내면서 쌍으로 묶으려면?",
     "Python 3.10 이상에서는 strict=True를 사용합니다.\n```python\nnames = ['봄', '여름']\ncounts = [3, 5]\npairs = list(zip(names, counts, strict=True))\n```\n길이가 다르면 순회 과정에서 ValueError가 발생합니다."),
    ("code", "Give a minimal example of a Java record representing an immutable point with a translation method.",
     "```java\npublic record Point(int x, int y) {\n    public Point translate(int dx, int dy) {\n        return new Point(x + dx, y + dy);\n    }\n}\n```\nThe original point keeps its coordinates. The method returns a new value."),
    ("math", "두 주사위를 굴렸을 때 눈의 합이 8일 확률을 구해 줘.",
     "공정한 주사위 두 개의 순서 있는 결과는 36가지입니다. 합이 8인 경우는 (2, 6), (3, 5), (4, 4), (5, 3), (6, 2)의 5가지입니다. 따라서 확률은 5/36입니다."),
    ("math", "A train covers 90 km in 75 minutes at a constant speed. How far does it travel in 20 minutes?",
     "Divide 90 by 75 to get 1.2 kilometres per minute. Multiplying by 20 gives 24 kilometres."),
    ("math", "수열 4, 9, 14, 19의 일반항과 20번째 항을 구해 줘.",
     "첫째 항은 4이고 공차는 5입니다. 첫 항의 번호를 1로 두면 일반항은 4 + 5(n − 1) = 5n − 1입니다. 20번째 항은 99입니다."),
    ("en", "Explain why a bicycle tire looks flatter when someone sits on the bicycle.",
     "The rider adds weight. The tire deforms until a larger patch of rubber touches the road, allowing the pressure inside the tire to support the extra force."),
    ("en", "Suggest a short checklist for organizing a photo collection by date.",
     "1. Make a backup before moving files.\n2. Check the capture dates in the image metadata.\n3. Group photos by year and month.\n4. Review files that lack a reliable timestamp separately."),
    ("en", "Describe a quiet railway platform at sunrise in two sentences.",
     "A thin band of sunlight crept over the rails and caught the brass edge of the station clock. Somewhere beyond the curve, a bird called twice and fell silent."),
    ("ja", "日本語で、雨の日に室内で楽しめる趣味を二つ紹介してください。",
     "一つ目は読書です。雨音を聞きながら短編小説をゆっくり読めます。二つ目は折り紙です。色や形を組み合わせて季節の飾りを作れます。"),
    ("ja", "「少々お待ちください」を親しい友人に使う自然な表現に直してください。",
     "「ちょっと待ってね」が自然です。友人との会話では、文末に「ね」を付けると柔らかい印象になります。"),
    ("zh", "为什么水壶里的水烧开后会看到白雾？",
     "水沸腾时产生的水蒸气本身是透明的。它遇到较冷的空气后会凝结成许多微小的水滴。这些小水滴散射光线，所以我们看到了白雾。"),
    ("zh", "用中文写一封简短的邮件，邀请同事周三下午讨论展览计划。",
     "各位同事好！想邀请大家在周三下午一起讨论展览计划，重点确认场地布置和时间安排。请提前整理好建议，期待大家参加。"),
)


# Calibration only. Each code request refers to the preceding explanation.
ESC_CAN_DIALOGUE = (
    ("드론의 ESC가 어떤 역할을 하는지 설명해 줘.",
     "ESC(Electronic Speed Controller)는 비행 제어기의 신호에 따라 모터의 회전 속도를 조절하는 전자 변속기입니다. 일부 제품은 온도도 보고합니다."),
    ("그 ESC의 온도 기록에서 평균과 최댓값을 구하는 Python 소스 코드를 보여 줘.",
     "```python\n"
     "temps = [32, 37, 39, 36]\n"
     "print(sum(temps) / len(temps), max(temps))\n"
     "```\n평균은 36°C이고 최고 온도는 39°C입니다."),
    ("이번에는 자동차의 CAN 통신이 무엇인지 설명해 줘.",
     "CAN(Controller Area Network)은 여러 차량 제어기가 하나의 버스에서 데이터를 주고받는 통신 방식입니다. 각 프레임의 식별자(ID)로 메시지를 구분합니다."),
    ("이어서 같은 ID의 CAN 프레임 수신 간격을 구하는 Python 소스 코드를 작성해 줘.",
     "기록된 (시각, ID) 쌍에서 0x321만 골라냅니다.\n```python\n"
     "can_log = [(0, 0x321), (4, 0x410), (10, 0x321), (21, 0x321)]\n"
     "times = [ms for ms, fid in can_log if fid == 0x321]\n"
     "print([b - a for a, b in zip(times, times[1:])])\n"
     "```\n수신 간격은 10ms와 11ms입니다."),
)


_READING = (
    ("강과 바다가 만나는 곳에서 물의 염분이 달라지는 까닭은?",
     "강을 따라 흘러온 민물과 바닷물이 섞이기 때문입니다. 비가 많이 내려 강물이 불어나면 민물이 더 멀리 퍼집니다. 밀물에는 바닷물이 강을 따라 올라오므로 같은 지점에서도 시간에 따라 염분이 달라집니다."),
    ("나무 그늘은 햇빛을 가리는 천막과 어떤 차이가 있어?",
     "둘 다 햇빛을 막아 지표면이 달아오르는 것을 줄입니다. 나무는 여기에 더해 잎의 기공을 통해 수분을 내보냅니다. 이 물이 증발하면서 주위의 열을 흡수하기 때문에 공기를 식히는 데에도 도움이 됩니다."),
    ("회의에서 정한 일과 논의 중인 일을 어떻게 나눠 기록하면 좋을까?",
     "결정한 일은 담당자와 기한을 함께 적어 두세요. 예를 들어 ‘다음 수요일까지 지수가 시안을 공유한다’처럼 한 문장으로 쓰면 확인하기 쉽습니다. 아직 논의 중인 일에는 결정을 내리기 위해 필요한 정보와 다음에 검토할 날짜를 남깁니다."),
    ("비가 그친 날의 풍경을 냄새와 소리를 중심으로 묘사해 줘.",
     "낮은 담장 너머에서 젖은 흙냄새가 올라왔다. 빗물받이 끝에 맺힌 물이 빈 양철통을 두드렸다. 골목을 돌아 나가던 자전거 바퀴가 물웅덩이에 길고 가느다란 파문을 남겼다. 저녁을 준비하는 집에서 참기름 냄새가 났다."),
    ("도시의 오래된 건물을 기록하는 사진집에 들어갈 서문을 써 줘.",
     "골목의 표정은 생각보다 자주 바뀐다. 어제 본 간판이 사라지고, 대문 앞에 놓여 있던 화분이 건너편 창가로 옮겨 간다. 몇 해 동안 같은 길을 걸으며 찍은 사진을 이 책에 모았다. 페이지를 넘기다 보면 건물만큼이나 그곳을 지나는 사람들의 시간이 보일 것이다."),
    ("Explain why the median can be useful when reporting typical waiting times.",
     "A single long delay can pull the arithmetic mean upward. The median describes the middle observation once the times are sorted. If half the customers waited less than five minutes and half waited longer, five minutes gives a useful picture of the middle. A high percentile can describe the longer waits separately."),
    ("How does a library catalog help someone who only remembers part of a title?",
     "The catalog can break a title into searchable words and keep an index pointing from each word to the records that contain it. A reader can enter the words they remember, narrow the matches by author or year, and inspect a short description before choosing a book."),
    ("Write a short note explaining a delay in a community garden project.",
     "The raised beds are ready, but the delivery of topsoil has been delayed by heavy rain. We will post a new planting date as soon as the supplier confirms delivery. Volunteers who are available this weekend can still help label the seedlings in the greenhouse."),
    ("Explain why unit tests should include an empty collection.",
     "Code that starts with the first element may work for every nonempty list and still fail on an empty one. A small example makes the intended behavior explicit. Depending on the contract, a function could return an empty result, return a default value, or raise a specific exception."),
    ("日記を続けるために、毎日できる小さな工夫を教えてください。",
     "寝る前に、その日に見たものを一つだけ書く時間を作ってみましょう。たとえば、駅の花壇で最初の花が咲いたことや、帰り道に聞こえた音などです。文章の長さを決めずに始めると、忙しい日でも続けやすくなります。"),
    ("写真の明るさを変えずに、構図を工夫する方法を説明してください。",
     "まず被写体の周りに余白を残し、視線が自然に集まる位置を探します。背景に余分なものがあるときは、少し横に移動してみてください。撮影する高さを変えるだけでも、手前と奥の関係が大きく変わります。"),
    ("为什么同一座山在不同季节看起来颜色不同？",
     "春天长出的嫩叶通常呈浅绿色，夏天的树冠更加浓密。到了秋天，一些树叶中的叶绿素逐渐分解，原来不明显的黄色也就显现出来。冬季落叶之后，岩石和树干占据了更大的视野。光照和空气湿度也会影响我们看到的颜色。"),
    ("介绍一种整理旅行笔记的方法。",
     "每天结束时先写下地点、时间和当天最难忘的一件事，再把照片和车票按顺序放好。回家以后，可以按主题把零散笔记分成交通、饮食和风景等几类。保留日期和地点，日后查找细节会更方便。"),
    ("로그 파일에서 시각 순서를 복원할 때 주의할 점은?",
     "각 기록의 시간대와 시계가 맞는지 먼저 확인합니다. 여러 시스템에서 모은 로그는 같은 기준 시각으로 변환한 뒤 정렬하세요. 같은 시각에 여러 줄이 기록됐다면 원래의 순번이나 요청 식별자를 함께 보관해야 순서를 다시 확인할 수 있습니다."),
    ("Python에서 리스트와 이터레이터의 차이를 파일 처리 예시로 설명해 줘.",
     "리스트에 파일의 모든 줄을 담으면 원하는 줄을 여러 번 읽을 수 있지만 파일 크기에 따라 메모리 사용량이 늘어납니다. 파일 객체를 직접 순회하면 한 줄씩 처리할 수 있습니다.\n```python\nwith open('notes.txt', encoding='utf-8') as source:\n    for line in source:\n        print(line.rstrip())\n```\n같은 내용을 다시 읽으려면 파일 위치를 처음으로 옮기거나 파일을 다시 엽니다."),
    ("How do I preserve the order of equal timestamps when merging two sorted logs?",
     "Define the tie rule before merging. For example, take the entry from the first stream whenever two timestamps are equal. Advance only that stream and compare again. Once a stream is empty, append the remaining entries from the other stream. The order within each input is preserved."),
)


def _training(rng, index):
    """Varied local table, text, translation, arithmetic and code exercises."""
    a, b, c = rng.sample(range(11, 500), 3)
    values = [rng.randrange(-50, 90) for _ in range(rng.randrange(9, 26))]
    ordered = sorted(values)
    subject = rng.choice(("방문객", "대출 도서", "신청 건수", "상품 수량", "입장권", "예약 건수"))
    place = rng.choice(("북쪽", "서쪽", "중앙", "동쪽", "남쪽"))
    kind = index % 12
    if kind == 0:
        return (f"{place} 지점의 월별 {subject} 집계가 {a}, {b}, {c}입니다. 합계와 월평균을 표로 정리해 줘.",
                f"| 구분 | 값 |\n|---|---:|\n| 합계 | {a+b+c} |\n| 평균 | {(a+b+c)/3:.2f} |\n\n합계를 3으로 나누고 소수 둘째 자리까지 표시했습니다.")
    if kind == 1:
        return (f"다음 관측값에서 음수를 제외하고 정렬하는 파이썬 코드를 설명해 줘.\n{values}",
                f"```python\nsamples = {values}\naccepted = sorted(x for x in samples if x >= 0)\nprint(accepted)\n```\n결과는 {[x for x in ordered if x>=0]}입니다. 원래 리스트는 바뀌지 않습니다.")
    if kind == 2:
        return (f"Summarize the range and number of observations for this time series.\n{values}",
                f"The smallest reading was {min(values)} and the largest was {max(values)}. The range was {max(values)-min(values)} across {len(values)} readings.")
    if kind == 3:
        return (f"次の数値から最小値と最大値を求め、昇順に並べてください。\n{values}",
                f"最小値は{ordered[0]}、最大値は{ordered[-1]}です。小さい順に並べた結果は次の通りです。\n{ordered}")
    if kind == 4:
        return (f"仓库有{a}本书，又收到{b}本，然后借出{min(c,a)}本。请列出计算过程。",
                f"收到新书后，仓库有 {a} + {b} = {a+b} 本书。借出 {min(c,a)} 本后，还剩 {a+b-min(c,a)} 本书。")
    if kind == 5:
        return (f"등차수열의 초항은 {a}, 공차는 {b}일 때 {c}번째 항을 구하고 검산해 줘.",
                f"일반항은 aₙ = {a} + (n − 1) × {b}입니다. n = {c}일 때 값은 {a+(c-1)*b}입니다. 이전 항 {a+(c-2)*b}에 공차만큼 더해도 같은 값이 나옵니다.")
    if kind == 6:
        return (f"Convert the numbers {values} to a CSV with a zero-based index and the square of each number.",
                "```csv\nindex,value,square\n" + "\n".join(f"{i},{v},{v*v}" for i,v in enumerate(values)) + "\n```")
    if kind == 7:
        return (f"Use JavaScript to pick the {a%5+2} smallest readings from {values} without modifying the input.",
                f"```javascript\nconst readings = {values};\nconst lowest = [...readings].sort((a,b) => a-b).slice(0,{a%5+2});\n```\nThis returns {ordered[:a%5+2]}. The spread creates a shallow copy before sorting.")
    if kind == 8:
        return (f"{place} 지점의 {subject}이 {a}에서 {b}로 바뀌었다는 내용을 업무 메모로 써 줘. 변동률도 표시해 줘.",
                f"이번 집계에서 {place} 지점의 {subject}은 {b}로 확인되었습니다. 이전 집계 {a} 대비 {abs(b-a)}만큼 {'증가' if b>a else '감소'}했습니다. 변동률은 {(b-a)/a:+.1%}입니다.")
    if kind == 9:
        return (f"다음을 영어로 옮겨 줘. 이번 주 전시에는 사진 {a}장과 그림 {b}점이 출품되었고, 첫날에는 {c}명이 방문했다.",
                f"This week's exhibition featured {a} photographs and {b} paintings, and {c} people visited on opening day.")
    if kind == 10:
        return (f"这组整数中有多少个负数？给出一段可以复用的 Python 代码。\n{values}",
                f"```python\ndef count_negative(nums):\n    return sum(1 for value in nums if value < 0)\n\nprint(count_negative({values}))\n```\n这里共有 {sum(v<0 for v in values)} 个负数。")
    return (f"Show a C++ loop that sums values strictly greater than {a%30} in {values}.",
            f"```cpp\n#include <vector>\nint sum_above() {{\n    std::vector<int> values{{{', '.join(map(str,values))}}};\n    int sum = 0;\n    for (int v : values) if (v > {a%30}) sum += v;\n    return sum;\n}}\n```\nThe total is {sum(v for v in values if v>a%30)}.")


def conversation(tokenizer, prompt, answer, *, first_turn=True):
    # Score the prediction *before* each answer token, including the first one.
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids
    bos = "<bos>" if first_turn else ""
    prefix = encode(bos + "<|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    text = encode(answer)
    if not text:
        raise ValueError("Empty calibration answer")
    return prefix + text + encode("<turn|>\n"), range(len(prefix)-1, len(prefix)+len(text)-1)


def _esc_can_segment(tokenizer):
    """Select evenly spaced prediction positions within each complete answer."""
    count, remainder = divmod(SAMPLES_PER_WINDOW, len(ESC_CAN_DIALOGUE))
    if remainder or count < 2:
        raise ValueError("ESC/CAN sampling requires an equal quota per answer")
    ids, selected = [], []
    for prompt, answer in ESC_CAN_DIALOGUE:
        tokens, span = conversation(tokenizer, prompt, answer, first_turn=not ids)
        if len(span) < count or len(ids) + len(tokens) > LENGTH:
            raise ValueError("Cannot fit the complete ESC/CAN dialogue and its answer samples")
        selected.extend(len(ids) + span[j * (len(span) - 1) // (count - 1)] for j in range(count))
        ids.extend(tokens)
    return ids, selected


def calibration(tokenizer, dev=False, *, fixed_samples=None):
    """Pack isolated segments and optionally record fixed sample indices by window."""
    if WIDE_CAPTURE and not dev:
        raise ValueError("Use the public sensitivity mix for the 1,024-window capture.")
    here = Path(__file__).parent
    rng = Random(SEED + int(dev))
    base_windows = DEV_WINDOWS if dev else BASE_TRAIN_WINDOWS
    rows = (here/"calibration.jsonl").read_text("utf-8-sig").splitlines()
    category = "development" if dev else "calibration"
    prompts = [r["prompt"] for r in map(json.loads,filter(str.strip,rows)) if r["category"] == category]
    examples = [("다음 문장을 정확히 인용해 줘.\n"+p, "“"+p+"”") for p in prompts]
    if not dev:
        for file in ("gemma4_plan.py.txt", "quantize_gemma4.py.txt"):
            lines = (here/file).read_text("utf8").splitlines()
            for i in range(0, len(lines), 16):
                examples.append(("이 파이썬 파일의 다음 부분을 코드 블록으로 정리해 줘.\n" +
                                 "\n".join(lines[i:i+16]), "```python\n" + "\n".join(lines[i:i+16]) + "\n```"))
        examples.extend(_READING)
    rng.shuffle(examples)
    samples = []
    index = rng.randrange(12)
    for i in range(DEV_WINDOWS if dev else TRAIN_WINDOWS):
        ids, segments, positions = [], [], []
        part = 0
        if LEGACY_WINDOW and not dev and i == BASE_TRAIN_WINDOWS:
            ids, selected = _esc_can_segment(tokenizer)
            if fixed_samples is not None:
                fixed_samples[i] = selected
        elif not dev and i % 4 == 0:
            # Longer conversational contexts retain prior turns within this segment.
            for prompt, answer in rng.sample(_READING, 8):
                tokens, _ = conversation(tokenizer, prompt, answer)
                if ids:
                    tokens = tokens[1:]
                if len(ids)+len(tokens)>LENGTH:
                    break
                ids.extend(tokens)
        if ids:
            positions.extend(range(len(ids)))
            segments.extend([0]*len(ids))
            part = 1
        while len(ids) < LENGTH:
            if examples and len(examples) > (base_windows-i-1) and part < 2:
                prompt, answer = examples.pop()
            else:
                prompt, answer = _training(rng, index)
                index += 1
            tokens, _ = conversation(tokenizer, prompt, answer)
            tokens = tokens[:LENGTH-len(ids)]
            ids.extend(tokens)
            segments.extend([part]*len(tokens))
            positions.extend(range(len(tokens)))
            part += 1
        samples.append((ids, segments, positions))
    return samples
