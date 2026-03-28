import React, { useState } from 'react';
import { GoogleGenerativeAI } from "@google/generative-ai";
import * as XLSX from 'xlsx';
import MLR from 'ml-regression-multivariate-linear';
import LogisticRegression from 'ml-logistic-regression';
import { Matrix } from 'ml-matrix';
import * as ss from 'simple-statistics';
import { Chart as ChartJS, LinearScale, PointElement, LineElement, Tooltip, Legend, Title, CategoryScale } from 'chart.js';
import { Scatter, Line } from 'react-chartjs-2';
import { Upload, BarChart2, Activity, CheckSquare, Square, TrendingUp, Filter, Clock, AlertCircle, Cpu, Sparkles } from 'lucide-react';
import './index.css';

ChartJS.register(LinearScale, PointElement, LineElement, Tooltip, Legend, Title, CategoryScale);

// Initialize Gemini AI


function App() {
  const [analysisType, setAnalysisType] = useState('MLR'); // 'MLR', 'LOGISTIC', 'TIME_SERIES'
  const [data, setData] = useState(null);
  const [columns, setColumns] = useState([]);
  const [textColumns, setTextColumns] = useState([]);
  const [selectedX, setSelectedX] = useState([]);
  const [selectedY, setSelectedY] = useState('');
  const [trainRatio, setTrainRatio] = useState(66);
  const [results, setResults] = useState(null);
  const [filename, setFilename] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [predictionInputs, setPredictionInputs] = useState({});
  const [predictionResult, setPredictionResult] = useState(null);
  const [aiReport, setAiReport] = useState('');
  const [isAiLoading, setIsAiLoading] = useState(false);
  const [personalAiReport, setPersonalAiReport] = useState('');
  const [rawAiReport, setRawAiReport] = useState('');
  const [isRawAiLoading, setIsRawAiLoading] = useState(false);
  const [isPersonalAiLoading, setIsPersonalAiLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState('데이터 분석 중...');

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setFilename(file.name);

    const reader = new FileReader();
    reader.onload = (evt) => {
      const bstr = evt.target.result;
      const wb = XLSX.read(bstr, { type: 'binary' });
      const wsname = wb.SheetNames[0];
      const ws = wb.Sheets[wsname];
      const parsedData = XLSX.utils.sheet_to_json(ws);

      if (parsedData.length > 0) {
        const cols = Object.keys(parsedData[0]);
        setColumns(cols);

        const textCols = [];
        cols.forEach(col => {
          let hasText = false;
          for (let i = 0; i < parsedData.length; i++) {
            const val = parsedData[i][col];
            if (val !== undefined && val !== null && val !== '') {
              const strVal = String(val).replace(/,/g, '').trim();
              if (isNaN(Number(strVal)) && strVal !== '') {
                hasText = true;
                break;
              }
            }
          }
          if (hasText) {
            textCols.push(col);
          }
        });
        setTextColumns(textCols);

        setSelectedX([]);
        setSelectedY('');
        setData(parsedData);
        setResults(null);
      }
    };
    reader.readAsBinaryString(file);
  };

  const toggleX = (col) => {
    if (selectedX.includes(col)) {
      setSelectedX(selectedX.filter(c => c !== col));
    } else {
      setSelectedX([...selectedX, col]);
    }
  };

  const runAnalysis = () => {
    if (!data) return;
    if (analysisType === 'MLR' || analysisType === 'LOGISTIC') {
      if (selectedX.length === 0) {
        alert("독립변수(X)를 최소 하나 이상 선택해주세요.");
        return;
      }
    }
    if (analysisType !== 'AI_DIRECT' && !selectedY) {
      alert("종속변수(Y)를 선택해주세요.");
      return;
    }

    setIsLoading(true);
    setLoadingMessage('잠시만 기다려 주세요. 데이터를 기반으로 정밀 분석을 수행하고 있습니다...');
    setResults(null);
    setPredictionResult(null);
    setPredictionInputs({});

    // Small timeout for visual feedback
    setTimeout(() => {
      try {
        setAiReport(''); // Reset AI report on new analysis
        if (analysisType === 'MLR') {
          runMLR();
        } else if (analysisType === 'LOGISTIC') {
          runLogistic();
        } else if (analysisType === 'TIME_SERIES') {
          runTimeSeries();
        } else if (analysisType === 'AI_DIRECT') {
          runRawAiAnalysis();
        }
      } catch (e) {
        console.error(e);
        alert("분석 중 오류가 발생했습니다: " + e.message);
      } finally {
        setIsLoading(false);
      }
    }, 500);
  };

  const generateAIInsight = async () => {
    if (!results) return;
    setIsAiLoading(true);
    setAiReport('');
    try {
      const apiKey = import.meta.env.VITE_GEMINI_API_KEY;
      const genAI_local = new GoogleGenerativeAI(apiKey);
      const model = genAI_local.getGenerativeModel({ model: "gemini-3-flash-preview" });
      let analysisData = "";
      if (results.type === 'MLR') {
        analysisData = `[연령/점수 다중회귀] R²: ${(results.r2_test * 100).toFixed(1)}%, 주요변수: ${results.importance.slice(0, 3).map(i => `${i.name}`).join(', ')}`;
      } else if (results.type === 'LOGISTIC') {
        analysisData = `[위험군 분류] 정확도: ${(results.testAccuracy * 100).toFixed(1)}%, 분석대상: ${results.classNames[0]} vs ${results.classNames[1]}`;
      } else if (results.type === 'TIME_SERIES') {
        analysisData = `[시계열 추세] 기울기: ${results.trendLine.m.toFixed(4)}, R²: ${((results.r2 || 0) * 100).toFixed(1)}%`;
      }
      const prompt = `프로젝트 통계 결과를 핵심적으로 분석해 주세요.\n분석 정보: ${analysisData}\n구성: 1.[한줄 요약] 2.[핵심 통계 해석] 3.[전략 제언]. 불필요한 미사여구 없이 아주 간결한 전문가 어조로 작성하세요.`;
      const result = await model.generateContent(prompt);
      setAiReport(result.response.text());
    } catch {
      setAiReport("분석 중 오류가 발생했습니다.");
    } finally {
      setIsAiLoading(false);
    }
  };

  const generatePersonalAIInsight = async () => {
    if (!predictionResult || !results) return;
    setIsPersonalAiLoading(true);
    setPersonalAiReport('');
    try {
      const apiKey = import.meta.env.VITE_GEMINI_API_KEY;
      const genAI_local = new GoogleGenerativeAI(apiKey);
      const model = genAI_local.getGenerativeModel({ model: "gemini-3-flash-preview" });
      let context = `예측된 결과 수치: ${predictionResult.toFixed(3)}\n`;
      selectedX.forEach((col, idx) => {
        const val = predictionInputs[col];
        const stats = results.scalingStats ? results.scalingStats[idx] : null;
        if (stats) {
          const diffFromMean = ((val - stats.mean) / (stats.std || 1)).toFixed(2);
          context += `- ${col}: ${val} (평균 대비 ${diffFromMean} 표준편차)\n`;
        }
      });
      const prompt = `당신은 시니어 웰니스 전문가입니다. 다음 개인 데이터(수치: ${predictionResult.toFixed(2)})를 바탕으로 분석해 주세요.\n${context}\n요청사항: 1.[인지 능력 상황 및 감소 분석] 2.[비슷한 지표/상관관계] 3.[맞춤형 가이드 2가지] 4.[한줄 요약]. 신뢰감 있는 전문가 어투로 간결하게 요약해서 작성하세요.`;
      const result = await model.generateContent(prompt);
      setPersonalAiReport(result.response.text());
    } catch {
      setPersonalAiReport("오류가 발생했습니다.");
    } finally {
      setIsPersonalAiLoading(false);
    }
  };

  const runRawAiAnalysis = async () => {
    if (!data) {
      alert("분석할 엑셀 파일을 먼저 업로드해 주세요.");
      return;
    }
    setIsRawAiLoading(true);
    setLoadingMessage('데이터 분석 전 단계: 엑셀 데이터를 정제하고 있습니다...');
    setRawAiReport('');
    setResults({ type: 'AI_DIRECT' });

    try {
      const apiKey = import.meta.env.VITE_GEMINI_API_KEY;
      const genAI_local = new GoogleGenerativeAI(apiKey);
      const model = genAI_local.getGenerativeModel({ model: "gemini-3-flash-preview" });

      // 정교한 데이터 정제: 의미 있는 컬럼만 골라내고 전송량 최적화
      const validCols = columns.filter(col => {
        return data.slice(0, 20).some(row => {
          const val = row[col];
          return val !== undefined && val !== null && String(val).trim() !== '';
        });
      }).slice(0, 15); // 최대 15개 핵심 컬럼으로 제한

      const sample = data.slice(0, 15).map(r => {
        const row = {};
        validCols.forEach(col => row[col] = r[col]);
        return row;
      });

      setLoadingMessage('AI 서버 연동 중: 시니어 웰니스 전문가가 파일을 읽고 분석 중입니다...');

      const prompt = `당신은 시니어 웰니스 및 데이터 사이언스 전문가입니다. 업로드된 파일 '${filename}'(총 ${data.length}행)의 데이터를 정밀 분석해 주세요.

[데이터 샘플 (핵심 변수 ${validCols.length}개 필터링)]
${JSON.stringify(sample, null, 2)}

요청 분석 내용:
1. [지표 체계 해석]: 데이터의 각 컬럼이 시니어의 인지 건강이나 활력과 어떤 연관성이 있는지 전문가적 시각으로 해석.
2. [핵심 관계 및 인사이트]: 데이터 내에서 발견되는 유의미한 패턴, 상관관계 및 예측 가능한 건강 지표 도출.
3. [웰니스 등급 모델 제언]: 이 데이터를 기반으로 사용자의 건강 상태를 '활력 등급'으로 점수화하기 위한 알고리즘적 아이디어.
4. [전략적 가이드라인]: 보험 연계나 시니어 맞춤형 서비스 개발을 위한 구체적인 데이터 활용 제언.

전문적이고 구조화된 한국어 마크다운 리포트로 아주 상세하게 작성하세요.`;

      const result = await model.generateContent(prompt);
      setLoadingMessage('마지막 단계: 전문 리포트를 생성하고 있습니다...');
      setRawAiReport(result.response.text());
    } catch (error) {
      console.error("Raw AI Error:", error);
      // Fallback for 404 / Model issues
      let solution = "1. 엑셀 파일의 데이터 양을 더 줄여보세요.\n2. API 키의 권한을 확인해 보세요.";
      if (error.message && error.message.includes('404')) {
        solution = "현재 Google AI 서버에서 선택한 모델을 찾을 수 없습니다(404). 관리자가 모델 이름을 업데이트해야 할 수 있습니다.";
      }
      setRawAiReport(`AI 분석 중 오류가 발생했습니다: ${error.message || '네트워크 응답 지연'}\n\n추천 해결 방법:\n${solution}`);
    } finally {
      setIsRawAiLoading(false);
    }
  };

  const downloadCleanedData = () => {
    if (!data || data.length === 0) {
      alert("먼저 엑셀 파일을 업로드해 주세요.");
      return;
    }

    // 1. 의미 있는 데이터가 하나라도 있는 컬럼 선별
    const validCols = columns.filter(col => {
      return data.some(row => {
        const val = row[col];
        return val !== undefined && val !== null && String(val).trim() !== '';
      });
    });

    // 2. 해당 컬럼들만 남긴 깔끔한 데이터 생성
    const cleanedRows = data.map(r => {
      const row = {};
      validCols.forEach(col => row[col] = r[col]);
      return row;
    });

    try {
      // 3. 엑셀 워크북 생성 및 시트 추가
      const ws = XLSX.utils.json_to_sheet(cleanedRows);
      const wb = XLSX.utils.book_new();
      XLSX.utils.book_append_sheet(wb, ws, "정제된데이터");

      // 4. 다운로드 실행
      XLSX.writeFile(wb, `cleaned_${filename || 'data'}.xlsx`);
      alert("데이터 정제가 완료되었습니다. 불필요한 빈 칸이 모두 제거된 파일이 다운로드됩니다.");
    } catch (error) {
      console.error("Download Error:", error);
      alert("파일 다운로드 중 오류가 발생했습니다.");
    }
  };

  const getSeededRandom = (seed) => {
    const x = Math.sin(seed++) * 10000;
    return x - Math.floor(x);
  };

  const shuffleWithSeed = (array, seed) => {
    const shuffled = [...array];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(getSeededRandom(seed + i) * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    return shuffled;
  };

  const runMLR = () => {
    const numericData = data.filter(r => {
      const strValY = String(r[selectedY] !== undefined ? r[selectedY] : '').replace(/,/g, '').trim();
      if (strValY === '' || isNaN(Number(strValY))) return false;
      for (let xCol of selectedX) {
        const strValX = String(r[xCol] !== undefined ? r[xCol] : '').replace(/,/g, '').trim();
        if (strValX === '' || isNaN(Number(strValX))) return false;
      }
      return true;
    }).map(r => {
      const xArr = selectedX.map(xCol => Number(String(r[xCol]).replace(/,/g, '').trim()));
      return { xRaw: xArr, y: Number(String(r[selectedY]).replace(/,/g, '').trim()) };
    });

    if (numericData.length < selectedX.length + 2) {
      alert("유효한 숫자형 데이터가 부족합니다.");
      return;
    }

    const scalingStats = selectedX.map((_, i) => {
      const vals = numericData.map(d => d.xRaw[i]);
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const std = Math.sqrt(vals.map(x => Math.pow(x - mean, 2)).reduce((a, b) => a + b, 0) / vals.length) || 1e-12;
      return { mean, std };
    });

    const processedData = numericData.map(d => ({
      ...d,
      xScaled: d.xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std)
    }));

    const shuffled = shuffleWithSeed(processedData, 12345);
    const trainSize = Math.floor(shuffled.length * (trainRatio / 100));
    const trainData = shuffled.slice(0, trainSize);
    const testData = shuffled.slice(trainSize);

    const trainXMatrix = trainData.map(p => p.xScaled);
    const trainYMatrix = trainData.map(p => [p.y]);

    const mlr = new MLR(trainXMatrix, trainYMatrix, { intercept: true });
    const weights = mlr.toJSON().weights.flat();

    const predict = (xRaw) => {
      const xScaled = xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std);
      const result = mlr.predict([xScaled]);
      return Number(result[0][0]);
    };

    const evaluate = (dataset) => {
      if (dataset.length === 0) return { r2: 0 };
      const dMeanY = dataset.reduce((sum, p) => sum + p.y, 0) / dataset.length;
      let sse = 0, sst = 0;
      dataset.forEach(p => {
        const predY = predict(p.xRaw);
        sse += Math.pow(p.y - predY, 2);
        sst += Math.pow(p.y - dMeanY, 2);
      });
      if (sst < 1e-12) return { r2: sse < 1e-12 ? 1 : 0 };
      return { r2: Math.max(0, Math.min(1, 1 - (sse / sst))) };
    };

    const duplicateWarning = selectedX.includes(selectedY) ? "경고: 종속변수(Y)가 독립변수(X) 리스트에도 포함되어 있습니다." : null;

    const importance = selectedX.map((name, i) => ({
      name,
      coefficient: weights[i],
      absCoeff: Math.abs(weights[i])
    })).sort((a, b) => b.absCoeff - a.absCoeff);

    setResults({
      type: 'MLR',
      equation: buildMLREquation(weights, scalingStats),
      trainPoints: trainData.map(d => ({ predY: predict(d.xRaw), actualY: d.y })),
      testPoints: testData.map(d => ({ predY: predict(d.xRaw), actualY: d.y })),
      r2_train: evaluate(trainData).r2,
      r2_test: evaluate(testData).r2,
      importance,
      warnings: [duplicateWarning].filter(Boolean),
      scalingStats,
      predictFn: predict,
      interpretation: "계수가 양수(+)이면 해당 변수가 증가할 때 결과값도 증가함을 의미하며, 음수(-)이면 반대를 의미합니다. 계수의 절대값이 클수록 결과에 미치는 영향력이 큽니다."
    });
  };

  const buildMLREquation = (weights, stats) => {
    let intercept = weights[weights.length - 1];
    const rawCoeffs = [];
    for (let i = 0; i < selectedX.length; i++) {
      const w = weights[i];
      const s = stats[i].std;
      const m = stats[i].mean;
      rawCoeffs.push(w / s);
      intercept -= (w * m / s);
    }

    let eqStr = `${selectedY} = `;
    rawCoeffs.forEach((c, i) => {
      eqStr += `${c.toFixed(3)}*(${selectedX[i]}) ${i < rawCoeffs.length - 1 ? '+ ' : ''}`;
    });
    eqStr += `${intercept >= 0 ? '+ ' : '- '}${Math.abs(intercept).toFixed(3)}`;
    return eqStr;
  };

  const runLogistic = () => {
    const classMap = new Map();
    data.forEach(r => {
      const val = String(r[selectedY] ?? '');
      if (val.trim() === '') return;
      classMap.set(val, (classMap.get(val) || 0) + 1);
    });
    const sortedClasses = [...classMap.entries()].sort((a, b) => b[1] - a[1]);
    if (sortedClasses.length < 2) {
      alert("로지스틱 분석을 위해서는 종속변수(Y)에 최소 2가지 이상의 범주가 필요합니다.");
      return;
    }
    const class0 = sortedClasses[1][0];
    const class1 = sortedClasses[0][0];

    const numericData = data.filter(r => {
      const val = String(r[selectedY] ?? '');
      if (val !== class0 && val !== class1) return false;
      for (let xCol of selectedX) {
        const strValX = String(r[xCol] || '').replace(/,/g, '').trim();
        if (strValX === '' || isNaN(Number(strValX))) return false;
      }
      return true;
    }).map(r => ({
      xRaw: selectedX.map(xCol => Number(String(r[xCol]).replace(/,/g, '').trim())),
      y: String(r[selectedY]) === class1 ? 1 : 0
    }));

    if (numericData.length < 5) {
      alert("데이터가 너무 부족합니다.");
      return;
    }

    const scalingStats = selectedX.map((_, i) => {
      const vals = numericData.map(d => d.xRaw[i]);
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const std = Math.sqrt(vals.map(x => Math.pow(x - mean, 2)).reduce((a, b) => a + b, 0) / vals.length) || 1e-12;
      return { mean, std };
    });

    const processedData = numericData.map(d => ({
      ...d,
      xScaled: d.xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std)
    }));

    const shuffled = shuffleWithSeed(processedData, 54321);
    const trainSize = Math.floor(shuffled.length * (trainRatio / 100));
    const trainData = shuffled.slice(0, trainSize);
    const testData = shuffled.slice(trainSize);

    const logreg = new LogisticRegression({ numSteps: 1500, learningRate: 0.1 });
    const X_train = new Matrix(trainData.map(d => d.xScaled));
    const Y_train = Matrix.columnVector(trainData.map(d => d.y));

    logreg.train(X_train, Y_train);

    const predict = (xRaw) => {
      const xScaled = xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std);
      const result = logreg.predict(new Matrix([xScaled]));
      return Number(result[0]);
    };

    const getAccuracy = (ds) => {
      if (ds.length === 0) return 0;
      const correct = ds.filter(d => predict(d.xRaw) === d.y).length;
      return correct / ds.length;
    };

    setResults({
      type: 'LOGISTIC',
      classNames: { 0: class0, 1: class1 },
      trainAccuracy: getAccuracy(trainData),
      testAccuracy: getAccuracy(testData),
      trainPoints: trainData.map((d, i) => ({ id: i, pred: predict(d.xRaw), actual: d.y })),
      testPoints: testData.map((d, i) => ({ id: i, pred: predict(d.xRaw), actual: d.y })),
      predictFn: predict,
      scalingStats,
      interpretation: `예측하려는 두 범주는 '${class0}'(0)와 '${class1}'(1)이며, ${class1}을(를) 더 긍정적인 결과(1)로 정의하여 분석했습니다.`
    });
  };

  const runTimeSeries = () => {
    const validData = data.filter(r => {
      const yVal = String(r[selectedY] || '').replace(/,/g, '').trim();
      return yVal !== '' && !isNaN(Number(yVal));
    }).map((r, i) => ({
      x: i,
      y: Number(String(r[selectedY]).replace(/,/g, '').trim())
    }));

    if (validData.length < 5) {
      alert("시계열 분석을 위해 최소 5개 이상의 데이터 포인트가 필요합니다.");
      return;
    }

    const regressionLine = ss.linearRegression(validData.map(d => [d.x, d.y]));
    const f = ss.linearRegressionLine(regressionLine);

    const forecast = [];
    const lastIdx = validData[validData.length - 1].x;
    for (let i = 1; i <= 10; i++) {
      forecast.push({ x: lastIdx + i, y: f(lastIdx + i) });
    }

    const r2 = ss.rSquared(validData.map(d => [d.x, d.y]), f);
    setResults({
      type: 'TIME_SERIES',
      trendLine: { m: regressionLine.m, b: regressionLine.b },
      points: validData,
      forecast: forecast,
      r2: r2,
      interpretation: `데이터가 시간이 지남에 따라 어떻게 변하는지 보여줍니다. 기울기(${regressionLine.m.toFixed(4)})가 0보다 크면 상향 곡선을 그리며 성장하는 추세임을 알 수 있습니다.`
    });
  };

  const getChartData = () => {
    if (!results) return null;
    if (results.type === 'MLR') {
      const allPoints = [...results.trainPoints, ...results.testPoints].filter(p => !isNaN(p.predY) && !isNaN(p.actualY));
      if (allPoints.length === 0) return { datasets: [] };

      const minVal = Math.min(...allPoints.map(p => Math.min(p.predY, p.actualY)));
      const maxVal = Math.max(...allPoints.map(p => Math.max(p.predY, p.actualY)));
      const range = maxVal - minVal;
      const pad = range > 0 ? range * 0.1 : 1;
      const perfectLine = [{ x: minVal - pad, y: minVal - pad }, { x: maxVal + pad, y: maxVal + pad }];

      return {
        datasets: [
          { type: 'line', label: '완벽한 예측선', data: perfectLine, borderColor: '#4F46E5', borderDash: [5, 5], borderWidth: 2, fill: false, pointRadius: 0 },
          { type: 'scatter', label: '학습용 데이터 (Train)', data: results.trainPoints.map(p => ({ x: p.predY, y: p.actualY })), backgroundColor: 'rgba(59, 130, 246, 0.6)' },
          { type: 'scatter', label: '평가용 데이터 (Test)', data: results.testPoints.map(p => ({ x: p.predY, y: p.actualY })), backgroundColor: 'rgba(236, 72, 153, 0.6)' }
        ]
      };
    } else if (results.type === 'LOGISTIC') {
      const allPoints = [...results.trainPoints, ...results.testPoints];
      return {
        labels: allPoints.map((_, i) => i + 1),
        datasets: [
          { type: 'scatter', label: '실제값 (Actual)', data: allPoints.map((p, i) => ({ x: i + 1, y: p.actual })), backgroundColor: 'rgba(156, 163, 175, 0.4)', pointRadius: 6 },
          { type: 'scatter', label: '예측값 (Predicted)', data: allPoints.map((p, i) => ({ x: i + 1, y: p.pred })), backgroundColor: '#4F46E5', pointRadius: 4, pointStyle: 'rectRot' }
        ]
      };
    } else if (results.type === 'TIME_SERIES') {
      return {
        labels: [...results.points.map(p => p.x), ...results.forecast.map(p => p.x)],
        datasets: [
          { label: '실제 데이터', data: results.points.map(p => p.y), borderColor: '#4F46E5', backgroundColor: 'rgba(79, 70, 229, 0.1)', fill: true, tension: 0.1 },
          { label: '추세선', data: results.points.map(p => results.trendLine.m * p.x + results.trendLine.b), borderColor: 'rgba(156, 163, 175, 0.8)', borderDash: [5, 5], fill: false, pointRadius: 0 },
          { label: '예측(Forecast)', data: Array(results.points.length).fill(null).concat(results.forecast.map(p => p.y)), borderColor: '#EC4899', borderDash: [2, 2], pointRadius: 5 }
        ]
      };
    }
    return null;
  };

  return (
    <div className="app-container">
      <header>
        <h1>Regression Insight</h1>
        <p>복잡한 데이터에서 숨겨진 의미를 찾아보세요</p>

        <div className="analysis-tabs">
          <button className={`analysis-tab ${analysisType === 'MLR' ? 'active' : ''}`} onClick={() => { setAnalysisType('MLR'); setResults(null); setSelectedX([]); setSelectedY(''); }}>
            <BarChart2 size={16} /> 다중 회귀 분석
          </button>
          <button className={`analysis-tab ${analysisType === 'LOGISTIC' ? 'active' : ''}`} onClick={() => { setAnalysisType('LOGISTIC'); setResults(null); setSelectedX([]); setSelectedY(''); }}>
            <Filter size={16} /> 로지스틱 회귀
          </button>
          <button className={`analysis-tab ${analysisType === 'TIME_SERIES' ? 'active' : ''}`} onClick={() => { setAnalysisType('TIME_SERIES'); setResults(null); setSelectedX([]); setSelectedY(''); }}>
            <Clock size={16} /> 시계열 기법
          </button>
          <button className={`analysis-tab ${analysisType === 'AI_DIRECT' ? 'active' : ''}`} onClick={() => { setAnalysisType('AI_DIRECT'); setResults(null); setSelectedX([]); setSelectedY(''); setRawAiReport(''); }}>
            <Sparkles size={16} /> AI 직접 분석
          </button>
        </div>
      </header>

      <div className="dashboard-grid">
        <aside className="panel">
          <h2><Activity size={20} /> 분석 설정</h2>

          <div className="form-group">
            <label>데이터 업로드 (Excel/CSV)</label>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <label className="file-upload-box">
                <Upload size={24} style={{ marginBottom: '0.5rem', color: '#6B7280' }} />
                <div>{filename ? filename : '클릭하여 파일 업로드'}</div>
                <input type="file" accept=".xlsx, .xls, .csv" onChange={handleFileUpload} />
              </label>
              {data && (
                <button
                  onClick={downloadCleanedData}
                  style={{
                    fontSize: '0.75rem',
                    padding: '6px 12px',
                    background: '#F1F5F9',
                    border: '1px solid #E2E8F0',
                    borderRadius: '6px',
                    color: '#475569',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '4px'
                  }}
                >
                  <Upload size={12} style={{ transform: 'rotate(180deg)' }} /> 정제된 데이터 받기 (용량 최적화)
                </button>
              )}
            </div>
          </div>


          {columns.length === 0 && (
            <div style={{ padding: '1rem', background: 'rgba(79,70,229,0.05)', borderRadius: '0.75rem', border: '1px dashed var(--primary)', textAlign: 'center', marginBottom: '1.5rem' }}>
              <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--primary)', fontWeight: 600 }}>
                파일을 먼저 업로드해 주세요
              </p>
            </div>
          )}

          {analysisType === 'AI_DIRECT' && (
            <div style={{ marginBottom: '1.5rem', padding: '1rem', background: '#F8FAFC', borderRadius: '0.75rem', border: '1px solid #E2E8F0' }}>
              <p style={{ margin: 0, fontSize: '0.85rem', color: '#64748B', lineHeight: 1.5 }}>
                <strong>AI 직접 분석 모드:</strong><br />
                변수 선택 없이 파일 전체 내용을 AI가 분석하여 웰니스 인사이트를 도출합니다.
              </p>
            </div>
          )}

          {columns.length > 0 && (
            <>
              {analysisType !== 'TIME_SERIES' && analysisType !== 'AI_DIRECT' && (
                <div className="form-group">
                  <label>독립 변수 (원인, X)</label>
                  <div className="checkbox-list" style={{ maxHeight: '180px', overflowY: 'auto', border: '1px solid var(--border)', padding: '0.5rem', borderRadius: '0.5rem', background: '#fff' }}>
                    {columns.map(c => (
                      <div key={c} onClick={() => toggleX(c)} style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer', padding: '4px 0' }}>
                        {selectedX.includes(c) ? <CheckSquare size={16} color="var(--primary)" /> : <Square size={16} color="#9CA3AF" />}
                        <span style={{ fontSize: '0.85rem' }}>{c} {textColumns.includes(c) && '(문자 포함)'}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {analysisType !== 'AI_DIRECT' && (
                <div className="form-group">
                  <label>종속 변수 (결과, Y)</label>
                  <select value={selectedY} onChange={e => setSelectedY(e.target.value)}>
                    <option value="">-- 변수 선택 --</option>
                    {columns.map(c => <option key={c} value={c}>{c}</option>)}
                  </select>
                  {analysisType === 'LOGISTIC' && <p style={{ fontSize: '0.75rem', color: 'var(--text-light)', marginTop: '6px' }}>* 업로드된 데이터에서 가장 많은 두 범주를 자동 분석합니다.</p>}
                </div>
              )}

              {analysisType !== 'TIME_SERIES' && analysisType !== 'AI_DIRECT' && (
                <div className="form-group">
                  <div className="label-row">
                    <label>학습용 데이터 비중</label>
                    <span style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--primary)' }}>{trainRatio}%</span>
                  </div>
                  <input type="range" min="10" max="90" value={trainRatio} onChange={e => setTrainRatio(Number(e.target.value))} />
                </div>
              )}


              <button className="btn-primary" onClick={runAnalysis}>
                {analysisType === 'MLR' ? '다중 회귀 분석 시작' :
                  analysisType === 'LOGISTIC' ? '로지스틱 분석 시작' : analysisType === 'AI_DIRECT' ? 'AI 정밀 분석 시작' : '시계열 추세 분석 시작'}
              </button>
            </>
          )}
        </aside>

        <main className="panel">
          <h2><TrendingUp size={20} /> 분석 인사이트 리포트</h2>

          {!results ? (
            <div style={{ textAlign: 'center', padding: '5rem 2rem', color: '#6B7280' }}>
              <AlertCircle size={48} style={{ opacity: 0.15, marginBottom: '1.5rem' }} />
              <p style={{ fontSize: '1.1rem' }}>데이터를 불러오고 분석을 실행해 보세요.</p>
            </div>
          ) : (
            <>
              <div className="metrics-grid">
                {results.type === 'AI_DIRECT' && (
                  <div className="panel" style={{ gridColumn: '1 / -1', background: 'linear-gradient(135deg, rgba(79,70,229,0.1) 0%, rgba(236,72,153,0.1) 100%)' }}>
                    <div className="panel-header">
                      <h2><Sparkles size={20} /> AI 데이터 정밀 분석 결과</h2>
                    </div>
                    <div style={{ padding: '1rem', whiteSpace: 'pre-wrap', lineHeight: '1.8', fontSize: '1.1rem' }}>
                      {isRawAiLoading ? '데이터를 분석 중입니다... 잠시만 기다려 주세요.' : (rawAiReport || '분석된 결과가 없습니다.')}
                    </div>
                  </div>
                )}

                {results.type === 'MLR' && (
                  <>
                    <div className="metric-card equation">
                      <h3>학습된 관계식 (Equation)</h3>
                      <div className="value" style={{ fontSize: '0.9rem', wordBreak: 'break-all' }}>{results.equation}</div>
                    </div>
                    <div className="metric-card">
                      <h3>학습 세트 결정계수 (R²)</h3>
                      <div className="value">{(results.r2_train * 100).toFixed(1)}%</div>
                    </div>
                    <div className="metric-card">
                      <h3>평가 세트 결정계수 (R²)</h3>
                      <div className="value">{(results.r2_test * 100).toFixed(1)}%</div>
                    </div>
                  </>
                )}
                {results.type === 'LOGISTIC' && (
                  <>
                    <div className="metric-card equation">
                      <h3>분석 범주 (Classes)</h3>
                      <div className="value" style={{ fontSize: '1.1rem' }}>0: {results.classNames[0]} ↔ 1: {results.classNames[1]}</div>
                    </div>
                    <div className="metric-card">
                      <h3>학습 분류 정확도</h3>
                      <div className="value">{(results.trainAccuracy * 100).toFixed(1)}%</div>
                    </div>
                    <div className="metric-card">
                      <h3>평가 분류 정확도</h3>
                      <div className="value">{(results.testAccuracy * 100).toFixed(1)}%</div>
                    </div>
                  </>
                )}
                {results.type === 'TIME_SERIES' && (
                  <>
                    <div className="metric-card equation">
                      <h3>분석된 데이터 추세</h3>
                      <div className="value" style={{ fontSize: '1.3rem' }}>{results.trendLine.m > 0 ? '전반적 상승 곡선 📈' : '전반적 하락 곡선 📉'}</div>
                    </div>
                    <div className="metric-card">
                      <h3>평균 변화 정도</h3>
                      <div className="value">{results.trendLine.m.toFixed(4)}</div>
                    </div>
                  </>
                )}
              </div>

              {results.type !== 'AI_DIRECT' && results.warnings && results.warnings.length > 0 && (
                <div style={{ marginBottom: '1.5rem', padding: '1rem', background: '#FEF2F2', border: '1px solid #FCA5A5', borderRadius: '0.75rem', color: '#B91C1C', fontSize: '0.9rem' }}>
                  {results.warnings.map((w, i) => <div key={i} style={{ display: 'flex', gap: '8px', marginBottom: i < results.warnings.length - 1 ? '4px' : 0 }}>
                    <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>{w}</span>
                  </div>)}
                </div>
              )}

              {results.type !== 'AI_DIRECT' && (
                <div className="panel" style={{ background: 'linear-gradient(135deg, rgba(79, 70, 229, 0.08), rgba(236, 72, 153, 0.08))', marginBottom: '2.5rem', border: '1px solid rgba(79, 70, 229, 0.15)' }}>
                  <h3 style={{ margin: '0 0 0.75rem 0', fontSize: '1rem', color: 'var(--primary)', fontWeight: 700 }}>📋 분석 결과 요약</h3>
                  <p style={{ margin: 0, fontSize: '1rem', lineHeight: 1.7, color: '#334155' }}>{results.interpretation}</p>
                </div>
              )}


              {results.importance && (
                <div style={{ marginBottom: '2.5rem' }}>
                  <h3 style={{ fontSize: '1.1rem', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <BarChart2 size={20} color="var(--primary)" /> 변수별 영향력 (Importance)
                  </h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                    {results.importance.map((item) => (
                      <div key={item.name} style={{ display: 'flex', alignItems: 'center', gap: '15px' }}>
                        <div style={{ minWidth: '120px', fontSize: '0.9rem', fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.name}</div>
                        <div style={{ flex: 1, height: '8px', background: '#F1F5F9', borderRadius: '4px', position: 'relative' }}>
                          <div style={{
                            position: 'absolute',
                            left: '0',
                            width: `${Math.min(100, (item.absCoeff / results.importance[0].absCoeff) * 100)}%`,
                            height: '100%',
                            background: item.coefficient > 0 ? 'linear-gradient(to right, #4F46E5, #818CF8)' : 'linear-gradient(to right, #EF4444, #F87171)',
                            borderRadius: '4px'
                          }} />
                        </div>
                        <div style={{ minWidth: '60px', fontSize: '0.85rem', textAlign: 'right', fontWeight: 700, color: item.coefficient > 0 ? '#4F46E5' : '#EF4444' }}>
                          {item.coefficient > 0 ? '+' : ''}{item.coefficient.toFixed(3)}
                        </div>
                      </div>
                    ))}
                  </div>
                  <p style={{ fontSize: '0.8rem', color: 'var(--text-light)', marginTop: '12px' }}>* 표준화된 계수(Standardized Coefficients) 기준입니다. 절대값이 클수록 영향력이 큽니다.</p>
                </div>
              )}

              {results.type !== 'AI_DIRECT' && (
                <div className="chart-container">
                  <div className="chart-title" style={{ marginBottom: '2rem' }}>
                    {results.type === 'MLR' ? '회귀 분석 성능 (예측 vs 실제)' :
                      results.type === 'LOGISTIC' ? '분류 결과 시연' : '추세 분석 및 미래 예측 시각화'}
                  </div>
                  <div style={{ height: '420px' }}>
                    {results.type === 'TIME_SERIES' ? (
                      <Line data={getChartData()} options={{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { position: 'bottom' } }
                      }} />
                    ) : (
                      <Scatter data={getChartData()} options={{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                          legend: { position: 'bottom' },
                          tooltip: {
                            callbacks: {
                              label: (context) => {
                                if (results.type === 'MLR') {
                                  return `예측: ${context.parsed.x.toFixed(2)}, 실제: ${context.parsed.y.toFixed(2)}`;
                                }
                                return context.label;
                              }
                            }
                          }
                        },
                        scales: {
                          x: {
                            title: { display: true, text: results.type === 'MLR' ? '예측값 (Predicted)' : '인덱스' }
                          },
                          y: {
                            title: { display: true, text: results.type === 'MLR' ? '실제값 (Actual)' : '데이터' },
                            beginAtZero: results.type === 'LOGISTIC',
                            ticks: results.type === 'LOGISTIC' ? {
                              stepSize: 1,
                              callback: function (value) {
                                if (value === 0) return results.classNames[0];
                                if (value === 1) return results.classNames[1];
                                return value;
                              }
                            } : {}
                          }
                        }
                      }} />
                    )}
                  </div>
                </div>
              )}


              <div className="ai-insight-panel">
                <div className="ai-header">
                  <Cpu size={28} />
                  <h3>AI 심층 분석 리포트</h3>
                  {isAiLoading && <Sparkles size={20} className="animate-pulse" />}
                </div>

                {!aiReport && !isAiLoading ? (
                  <div style={{ textAlign: 'center', padding: '20px 0' }}>
                    <button className="btn-ai" onClick={generateAIInsight}>
                      <Sparkles size={18} /> AI 분석 시작하기
                    </button>
                    <p style={{ margin: 0, opacity: 0.8, fontSize: '0.9rem' }}>
                      회귀 결과를 바탕으로 AI 시니어 전문가가 심층 인사이트를 도출합니다.
                    </p>
                  </div>
                ) : isAiLoading ? (
                  <div className="ai-content">
                    데이터 패턴을 다각도로 분석 중입니다...
                    <span className="typing-cursor"></span>
                  </div>
                ) : (
                  <div className="ai-content fade-in">
                    {aiReport}
                  </div>
                )}
              </div>

              {results.predictFn && (
                <div className="panel simulator" style={{ marginTop: '2.5rem' }}>
                  <div className="simulator-header">
                    <h3><Activity size={18} /> 실시간 예측 시뮬레이터</h3>
                    <p>학습된 모델을 사용하여 새로운 데이터의 결과를 예측해 보세요.</p>
                  </div>

                  <div className="simulator-grid">
                    <div className="input-fields">
                      {selectedX.map((col, idx) => (
                        <div key={col} className="form-group sm">
                          <label title={col}>{col} 값 입력</label>
                          <input
                            type="number"
                            placeholder={`${results.scalingStats[idx].mean.toFixed(2)} (평균값)`}
                            value={predictionInputs[col] || ''}
                            onChange={e => setPredictionInputs({ ...predictionInputs, [col]: e.target.value })}
                          />
                        </div>
                      ))}
                      <button className="btn-primary" onClick={() => {
                        const inputs = selectedX.map(col => Number(predictionInputs[col] || results.scalingStats[selectedX.indexOf(col)].mean));
                        setPredictionResult(results.predictFn(inputs));
                      }}>예측하기</button>
                    </div>

                    <div className="simulator-box">
                      <div className="box-label">예측 결과 ({selectedY})</div>
                      <div className="box-value">
                        {predictionResult !== null ? (
                          <>
                            {results.type === 'LOGISTIC' ? (
                              <div style={{ color: 'var(--primary)' }}>
                                {predictionResult === 1 ? results.classNames[1] : results.classNames[0]}
                              </div>
                            ) : (
                              <div style={{ color: 'var(--primary)' }}>{predictionResult.toFixed(4)}</div>
                            )}

                            <div className="personal-ai-section" style={{ marginTop: '1.5rem', padding: '1rem', background: 'rgba(255,255,255,0.05)', borderRadius: '12px', border: '1px solid rgba(255,255,255,0.1)' }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
                                <h4 style={{ margin: 0, fontSize: '0.95rem' }}><Sparkles size={16} color="#818CF8" /> AI 맞춤 분석 리포트</h4>
                                <button
                                  className="btn-ai sm"
                                  onClick={generatePersonalAIInsight}
                                  disabled={isPersonalAiLoading}
                                  style={{ padding: '4px 12px', fontSize: '0.8rem' }}
                                >
                                  {isPersonalAiLoading ? '분석 중...' : '개인 리포트 생성'}
                                </button>
                              </div>

                              {personalAiReport ? (
                                <div style={{ fontSize: '0.9rem', lineHeight: '1.6', whiteSpace: 'pre-wrap', color: '#E2E8F0' }}>
                                  {personalAiReport}
                                </div>
                              ) : (
                                <div style={{ fontSize: '0.85rem', color: '#94A3B8', textAlign: 'center', padding: '10px 0' }}>
                                  위 수치를 바탕으로 한 맞춤형 건강 가이드를 생성하려면 버튼을 누르세요.
                                </div>
                              )}
                            </div>
                          </>
                        ) : (
                          <div style={{ color: '#94A3B8', fontSize: '1rem' }}>값을 입력하고 버튼을 누르세요</div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </main>
      </div>

      {(isLoading || isRawAiLoading || isAiLoading || isPersonalAiLoading) && (
        <div className="loading-overlay">
          <div className="spinner"></div>
          <p>{loadingMessage}</p>
        </div>
      )}
    </div>
  );
}

export default App;
