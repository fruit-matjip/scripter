/**
 * 과일맛집 기간제·단시간근로자 표준근로계약서 생성 스크립트
 *
 * 사용법:
 *   npm install docx
 *   node scripts/generate-contract.js [출력경로.docx]
 *
 * 계약 조건은 아래 CONFIG 에서만 수정하면 본문·표·합계가 모두 따라갑니다.
 */

const fs = require("fs");
const path = require("path");
const {
  Document,
  Packer,
  Paragraph,
  TextRun,
  Table,
  TableRow,
  TableCell,
  WidthType,
  AlignmentType,
  HeadingLevel,
  BorderStyle,
  ShadingType,
  VerticalMergeType,
  VerticalAlign,
} = require("docx");

// ---------------------------------------------------------------------------
// CONFIG
// ---------------------------------------------------------------------------

const CONFIG = {
  사업체명: "과일맛집",
  근무장소: "서울특별시 강서구 강서로 341, 15호 과일맛집",
  업무내용: "과일 손질, 케이크 제조 및 출고 업무",

  계약시작일: "2026-08-07",
  계약종료일: "2026-08-13",
  작성일: "2026-08-10",

  시업시각: "08:00",
  종업시각: "12:30",
  휴게시작: "12:00",
  휴게종료: "12:30",
  휴게분: 30,
  일소정근로시간: 4,

  주휴일: "일요일",

  // 시급 구성 (합계가 시급과 일치해야 함)
  기본시급: 10735, // 통상시급 (2026년 최저임금 10,320원 이상)
  주휴수당시급: 2147, // 기본시급의 20% = 법정 비례 주휴수당
  월차수당시급: 618, // 월 단위 유급휴가(월차) 수당 사전지급분

  // 근로일 달력: 구분은 "근로일" | "휴무일" | "주휴일(유급)"
  일정: [
    { 날짜: "8월 7일", 요일: "금", 구분: "근로일" },
    { 날짜: "8월 8일", 요일: "토", 구분: "휴무일" },
    { 날짜: "8월 9일", 요일: "일", 구분: "주휴일(유급)" },
    { 날짜: "8월 10일", 요일: "월", 구분: "근로일" },
    { 날짜: "8월 11일", 요일: "화", 구분: "근로일" },
    { 날짜: "8월 12일", 요일: "수", 구분: "근로일" },
    { 날짜: "8월 13일", 요일: "목", 구분: "근로일" },
  ],

  갱신표: [
    { 차수: "1차", 기간: "2026. 8. 7. ~ 2026. 8. 13.", 비고: "본 계약 (근로일 5일)" },
    { 차수: "2차", 기간: "2026. 8. 14. ~ 2026. 9. 13.", 비고: "1개월" },
    { 차수: "3차", 기간: "2026. 9. 14. ~ 2026. 10. 13.", 비고: "1개월" },
    { 차수: "4차", 기간: "2026. 10. 14. ~ 2026. 11. 13.", 비고: "1개월" },
  ],

  사회보험자격취득일: "2026. 8. 7.",
};

// ---------------------------------------------------------------------------
// 파생 계산
// ---------------------------------------------------------------------------

const 시급 = CONFIG.기본시급 + CONFIG.주휴수당시급 + CONFIG.월차수당시급;
const 근로일수 = CONFIG.일정.filter((d) => d.구분 === "근로일").length;
const 총소정근로시간 = 근로일수 * CONFIG.일소정근로시간;
const 체류시간표기 = (() => {
  const 분 = CONFIG.일소정근로시간 * 60 + CONFIG.휴게분;
  const h = Math.floor(분 / 60);
  const m = 분 % 60;
  return m ? `${h}시간 ${m}분` : `${h}시간`;
})();

const 기본급합계 = CONFIG.기본시급 * 총소정근로시간;
const 주휴수당합계 = CONFIG.주휴수당시급 * 총소정근로시간;
const 월차수당합계 = CONFIG.월차수당시급 * 총소정근로시간;
const 총지급액 = 시급 * 총소정근로시간;

const won = (n) => `${n.toLocaleString("ko-KR")}원`;
const ymd = (iso) => {
  const [y, m, d] = iso.split("-").map(Number);
  return `${y}년 ${m}월 ${d}일`;
};
const ymdDot = (iso) => {
  const [y, m, d] = iso.split("-").map(Number);
  return `${y}. ${m}. ${d}.`;
};

// 시급 구성 합계 검증
if (시급 !== 13500) {
  throw new Error(`시급 구성 합계가 13,500원이 아닙니다: ${시급}`);
}
if (기본급합계 + 주휴수당합계 + 월차수당합계 !== 총지급액) {
  throw new Error("항목별 합계가 총 지급액과 일치하지 않습니다.");
}

// ---------------------------------------------------------------------------
// 문서 구성 헬퍼
// ---------------------------------------------------------------------------

const FONT = "맑은 고딕";
const CONTENT_WIDTH = 9600; // DXA

const BORDER = { style: BorderStyle.SINGLE, size: 4, color: "666666" };
const TABLE_BORDERS = {
  top: BORDER,
  bottom: BORDER,
  left: BORDER,
  right: BORDER,
  insideHorizontal: BORDER,
  insideVertical: BORDER,
};

const HEADER_SHADING = { type: ShadingType.CLEAR, fill: "EFEFEF", color: "auto" };

/** 본문 문단 */
function p(text, opts = {}) {
  const {
    bold = false,
    size = 20,
    indent = 0,
    spacingBefore = 0,
    spacingAfter = 60,
    alignment = AlignmentType.LEFT,
  } = opts;
  return new Paragraph({
    alignment,
    indent: indent ? { left: indent, hanging: 200 } : undefined,
    spacing: { before: spacingBefore, after: spacingAfter, line: 280 },
    children: [new TextRun({ text, bold, size, font: FONT })],
  });
}

/** 조 제목 (제1조 (근로계약기간)) */
function article(title) {
  return new Paragraph({
    spacing: { before: 220, after: 80, line: 280 },
    border: { left: { style: BorderStyle.SINGLE, size: 12, color: "333333", space: 6 } },
    children: [new TextRun({ text: title, bold: true, size: 22, font: FONT })],
  });
}

function cell(text, opts = {}) {
  const {
    width,
    bold = false,
    alignment = AlignmentType.CENTER,
    shading,
    columnSpan,
    verticalMerge,
    size = 19,
  } = opts;
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    columnSpan,
    verticalMerge,
    shading,
    verticalAlign: VerticalAlign.CENTER,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [
      new Paragraph({
        alignment,
        spacing: { before: 0, after: 0, line: 260 },
        children: [new TextRun({ text, bold, size, font: FONT })],
      }),
    ],
  });
}

function table(columnWidths, rows) {
  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths,
    borders: TABLE_BORDERS,
    rows,
  });
}

function spacer(after = 120) {
  return new Paragraph({ spacing: { after }, children: [] });
}

// ---------------------------------------------------------------------------
// 표
// ---------------------------------------------------------------------------

function 근로시간표() {
  const widths = [1600, 1000, 2200, 2900, 1900];
  const head = new TableRow({
    tableHeader: true,
    children: [
      cell("날짜", { width: widths[0], bold: true, shading: HEADER_SHADING }),
      cell("요일", { width: widths[1], bold: true, shading: HEADER_SHADING }),
      cell("구분", { width: widths[2], bold: true, shading: HEADER_SHADING }),
      cell("시업 ~ 종업", { width: widths[3], bold: true, shading: HEADER_SHADING }),
      cell("소정근로시간", { width: widths[4], bold: true, shading: HEADER_SHADING }),
    ],
  });

  const body = CONFIG.일정.map((d) => {
    const 근로 = d.구분 === "근로일";
    return new TableRow({
      children: [
        cell(d.날짜, { width: widths[0] }),
        cell(d.요일, { width: widths[1] }),
        cell(d.구분, { width: widths[2], bold: !근로 }),
        cell(근로 ? `${CONFIG.시업시각} ~ ${CONFIG.종업시각}` : "-", { width: widths[3] }),
        cell(근로 ? `${CONFIG.일소정근로시간}시간` : "-", { width: widths[4] }),
      ],
    });
  });

  const total = new TableRow({
    children: [
      cell("계약기간 총 소정근로시간", {
        width: widths[0] + widths[1] + widths[2] + widths[3],
        columnSpan: 4,
        bold: true,
        shading: HEADER_SHADING,
      }),
      cell(`${총소정근로시간}시간`, { width: widths[4], bold: true, shading: HEADER_SHADING }),
    ],
  });

  return table(widths, [head, ...body, total]);
}

function 시급구성표() {
  const widths = [3200, 2800, 3600];
  const row = (a, b, c, bold = false) =>
    new TableRow({
      children: [
        cell(a, { width: widths[0], bold, alignment: AlignmentType.LEFT }),
        cell(b, { width: widths[1], bold, alignment: AlignmentType.RIGHT }),
        cell(c, { width: widths[2], bold }),
      ],
    });

  return table(widths, [
    new TableRow({
      tableHeader: true,
      children: [
        cell("지급의 내용", { width: widths[0], bold: true, shading: HEADER_SHADING }),
        cell("금액", { width: widths[1], bold: true, shading: HEADER_SHADING }),
        cell("비고", { width: widths[2], bold: true, shading: HEADER_SHADING }),
      ],
    }),
    row("기본시급", won(CONFIG.기본시급), "통상시급"),
    row("주휴수당", won(CONFIG.주휴수당시급), "소정근로시간 비례"),
    row("월차수당", won(CONFIG.월차수당시급), "제8조에 따라 사전지급"),
    row("합계 (시급)", won(시급), "-", true),
  ]);
}

function 총임금표() {
  const widths = [2800, 3600, 3200];
  const row = (a, b, c, bold = false) =>
    new TableRow({
      children: [
        cell(a, { width: widths[0], bold, alignment: AlignmentType.LEFT }),
        cell(b, { width: widths[1], bold }),
        cell(c, { width: widths[2], bold, alignment: AlignmentType.RIGHT }),
      ],
    });
  const 산식 = (단가) => `${단가.toLocaleString("ko-KR")}원 × ${총소정근로시간}h`;

  return table(widths, [
    new TableRow({
      tableHeader: true,
      children: [
        cell("항목", { width: widths[0], bold: true, shading: HEADER_SHADING }),
        cell("산식", { width: widths[1], bold: true, shading: HEADER_SHADING }),
        cell("금액", { width: widths[2], bold: true, shading: HEADER_SHADING }),
      ],
    }),
    row("기본급", 산식(CONFIG.기본시급), won(기본급합계)),
    row("주휴수당", 산식(CONFIG.주휴수당시급), won(주휴수당합계)),
    row("월차수당", 산식(CONFIG.월차수당시급), won(월차수당합계)),
    row("총 지급액", 산식(시급), won(총지급액), true),
  ]);
}

function 갱신표() {
  const widths = [1400, 4800, 3400];
  return table(widths, [
    new TableRow({
      tableHeader: true,
      children: [
        cell("차수", { width: widths[0], bold: true, shading: HEADER_SHADING }),
        cell("계약기간", { width: widths[1], bold: true, shading: HEADER_SHADING }),
        cell("비고", { width: widths[2], bold: true, shading: HEADER_SHADING }),
      ],
    }),
    ...CONFIG.갱신표.map((r, i) =>
      new TableRow({
        children: [
          cell(r.차수, { width: widths[0] }),
          cell(r.기간, { width: widths[1] }),
          cell(r.비고, { width: widths[2], bold: i === 0 }),
        ],
      })
    ),
  ]);
}

function 서명표() {
  const widths = [1400, 4800, 3400];
  const 구분 = (text, merge) =>
    cell(merge === VerticalMergeType.CONTINUE ? "" : text, {
      width: widths[0],
      bold: true,
      shading: HEADER_SHADING,
      verticalMerge: merge,
    });
  const 필드 = (text, w, size = 19) =>
    cell(text, { width: w, alignment: AlignmentType.LEFT, size });

  const rows = [
    new TableRow({
      children: [
        구분("사업주", VerticalMergeType.RESTART),
        필드(`사업체명 : ${CONFIG.사업체명}`, widths[1]),
        필드("전화 :", widths[2]),
      ],
    }),
    new TableRow({
      children: [
        구분("사업주", VerticalMergeType.CONTINUE),
        필드(`주소 : ${CONFIG.근무장소.replace(` ${CONFIG.사업체명}`, "")}`, widths[1]),
        필드("", widths[2]),
      ],
    }),
    new TableRow({
      children: [
        구분("사업주", VerticalMergeType.CONTINUE),
        필드("사업자등록번호 :", widths[1]),
        필드("", widths[2]),
      ],
    }),
    new TableRow({
      children: [
        구분("사업주", VerticalMergeType.CONTINUE),
        필드("대표자 :                                   (서명 또는 인)", widths[1]),
        필드("", widths[2]),
      ],
    }),
    new TableRow({
      children: [
        구분("근로자", VerticalMergeType.RESTART),
        필드("주소 :", widths[1]),
        필드("연락처 :", widths[2]),
      ],
    }),
    new TableRow({
      children: [
        구분("근로자", VerticalMergeType.CONTINUE),
        필드("생년월일 :", widths[1]),
        필드("", widths[2]),
      ],
    }),
    new TableRow({
      children: [
        구분("근로자", VerticalMergeType.CONTINUE),
        필드("성명 :                                     (서명 또는 인)", widths[1]),
        필드("", widths[2]),
      ],
    }),
  ];

  return table(widths, rows);
}

// ---------------------------------------------------------------------------
// 본문
// ---------------------------------------------------------------------------

const children = [
  new Paragraph({
    heading: HeadingLevel.HEADING_1,
    alignment: AlignmentType.CENTER,
    spacing: { after: 240 },
    children: [
      new TextRun({ text: "기간제·단시간근로자 표준근로계약서", bold: true, size: 32, font: FONT }),
    ],
  }),

  p(
    `${CONFIG.사업체명}(이하 "사업주"라 함)과 ______________(이하 "근로자"라 함)은 다음과 같이 근로계약을 체결한다.`,
    { spacingAfter: 160 }
  ),

  article("제1조 (근로계약기간)"),
  p(`${ymd(CONFIG.계약시작일)} ~ ${ymd(CONFIG.계약종료일)} (실제 근로일 ${근로일수}일)`),

  article("제2조 (근무장소)"),
  p(CONFIG.근무장소),

  article("제3조 (업무의 내용)"),
  p(CONFIG.업무내용),

  article("제4조 (근로일 및 근로시간)"),
  근로시간표(),
  spacer(100),
  p(`① 1일 소정근로시간 : ${CONFIG.일소정근로시간}시간 (휴게시간 제외)`, { indent: 200 }),
  p(`② 주휴일 : ${CONFIG.주휴일} (유급)`, { indent: 200 }),

  article("제5조 (휴게시간)"),
  p(`① 근로기준법 제54조에 따라 1일 ${CONFIG.휴게분}분의 휴게시간을 부여한다.`, { indent: 200 }),
  p(
    `② 휴게시간은 원칙적으로 ${CONFIG.휴게시작} ~ ${CONFIG.휴게종료}으로 하되, 업무 상황에 따라 근로시간 도중 조정하여 부여할 수 있다.`,
    { indent: 200 }
  ),
  p("③ 휴게시간은 근로자가 자유롭게 이용할 수 있으며, 근로시간에 산입하지 아니한다.", {
    indent: 200,
  }),
  p(
    `④ 따라서 근로자의 사업장 체류시간은 1일 ${체류시간표기}(${CONFIG.시업시각} ~ ${CONFIG.종업시각})이고, 소정근로시간은 ${CONFIG.일소정근로시간}시간이다.`,
    { indent: 200 }
  ),

  article("제6조 (임금)"),
  p(`① 시급 : ${won(시급)} — 아래 항목을 모두 포함한 금액이다.`, { indent: 200, bold: true }),
  spacer(60),
  시급구성표(),
  spacer(140),
  p(`② 계약기간 총 임금 (소정근로시간 ${총소정근로시간}시간 기준)`, { indent: 200 }),
  spacer(60),
  총임금표(),
  spacer(140),
  p("③ 임금지급일 : 2026년       월       일 (계약종료일로부터 14일 이내)", { indent: 200 }),
  p("④ 지급방법 : 근로자 명의 예금통장에 입금", { indent: 200 }),
  p(
    `⑤ 소정근로시간을 초과한 근로에 대하여는 기본시급(${won(CONFIG.기본시급)})의 100분의 150을 지급한다.`,
    { indent: 200 }
  ),
  p("⑥ 상기 시급에는 퇴직금이 포함되어 있지 아니하다.", { indent: 200 }),

  article("제7조 (주휴수당)"),
  p(
    "제6조의 주휴수당은 근로자의 소정근로시간에 비례하여 산정한 법정 주휴수당을 상회하는 금액으로, 계약기간 전체에 대하여 선지급한다.",
    { indent: 200 }
  ),

  article("제8조 (월차수당 및 유급휴가)"),
  p(
    "① 본 계약기간은 1개월 미만이므로 근로기준법 제60조 제2항에 따른 유급휴가(월차)는 발생하지 아니한다.",
    { indent: 200 }
  ),
  p(
    "② 다만 제10조에 따라 근로계약이 갱신되어 계속근로기간이 1개월 이상이 되는 경우 1개월 개근 시 발생하는 1일의 유급휴가(월차)에 대한 수당은, 제6조에 따라 시급에 포함하여 매 지급기마다 사전 지급한다.",
    { indent: 200 }
  ),
  p(
    "③ 제2항의 사전 지급에도 불구하고 근로자의 유급휴가 청구권은 제한되지 아니하며, 근로자는 원하는 시기에 유급휴가를 사용할 수 있다.",
    { indent: 200, bold: true }
  ),

  article("제9조 (사회보험 적용)"),
  p(
    `☑ 고용보험   ☑ 산재보험   ☑ 국민연금   ☑ 건강보험   (4대보험 전부 가입 / ${CONFIG.사회보험자격취득일} 자격취득)`,
    { indent: 200 }
  ),

  article("제10조 (계약의 갱신)"),
  p(
    "① 본 계약 만료 후 사업주와 근로자의 합의에 따라 다음과 같이 1개월 단위로 근로계약을 갱신할 수 있다.",
    { indent: 200 }
  ),
  spacer(60),
  갱신표(),
  spacer(140),
  p(
    "② 갱신 여부는 근무평가 및 사업장 사정에 따라 결정하며, 본 조항이 계약의 갱신을 보장하는 것은 아니다.",
    { indent: 200 }
  ),
  p(
    "③ 계약이 갱신되는 경우 본 계약조건을 계약기간에 동일하게 적용하되, 별도의 근로계약서를 작성·교부한다.",
    { indent: 200 }
  ),
  p(
    `④ 계약이 갱신되는 경우 계속근로기간은 최초 근로계약시일(${ymdDot(CONFIG.계약시작일)})부터 기산한다.`,
    { indent: 200 }
  ),

  article("제11조 (근로계약서 교부)"),
  p("사업주는 본 계약서를 사본하여 근로자에게 즉시 교부한다. (근로기준법 제17조)", {
    indent: 200,
  }),

  article("제12조 (기타)"),
  p("본 계약에 정함이 없는 사항은 근로기준법령에 의한다.", { indent: 200 }),

  spacer(360),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 200, after: 300 },
    children: [new TextRun({ text: ymd(CONFIG.작성일), bold: true, size: 22, font: FONT })],
  }),

  서명표(),
  spacer(120),
  p("※ 본 계약서는 2부를 작성하여 사업주와 근로자가 각 1부씩 보관한다.", { size: 18 }),
];

// ---------------------------------------------------------------------------
// 출력
// ---------------------------------------------------------------------------

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: FONT, size: 20 } },
    },
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: 11906, height: 16838 }, // A4
          margin: { top: 1000, right: 1150, bottom: 1000, left: 1150 },
        },
      },
      children,
    },
  ],
});

const outPath =
  process.argv[2] ||
  path.join(__dirname, "..", "contracts", `${CONFIG.계약시작일}_단시간근로계약서.docx`);

fs.mkdirSync(path.dirname(outPath), { recursive: true });
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(outPath, buf);
  console.log(`생성 완료: ${outPath}`);
  console.log(
    `  계약기간 ${ymdDot(CONFIG.계약시작일)} ~ ${ymdDot(CONFIG.계약종료일)} / 근로일 ${근로일수}일 / 총 ${총소정근로시간}시간`
  );
  console.log(`  시급 ${won(시급)} (기본 ${won(CONFIG.기본시급)} + 주휴 ${won(CONFIG.주휴수당시급)} + 월차 ${won(CONFIG.월차수당시급)})`);
  console.log(`  총 지급액 ${won(총지급액)}`);
});
