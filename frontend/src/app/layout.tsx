import type { Metadata } from 'next';
import { Inspector } from 'react-dev-inspector';
import './globals.css';

export const metadata: Metadata = {
  title: {
    default: '面向实验教学的具身感知-交互-评价系统 | AI 视频分析平台',
    template: '%s | 面向实验教学的具身感知-交互-评价系统',
  },
  description:
    '基于深度学习的视频分析平台，专为化学、物理、生物实验操作的智能识别与评价设计。支持预录制视频分析和实时摄像头分析，自动识别关键动作，评估操作规范性与完整性，生成详细评分报告和个性化改进建议。',
  keywords: [
    '实验教学',
    '具身感知',
    '视频分析',
    'AI评价',
    '物理实验',
    '化学实验',
    '生物实验',
    '深度学习',
    '智能识别',
  ],
  authors: [{ name: 'Embodied Experiment Teaching Evaluation System' }],
  generator: 'Embodied Experiment Teaching Evaluation System',
  openGraph: {
    title: '面向实验教学的具身感知-交互-评价系统 | AI 视频分析平台',
    description:
      '基于深度学习的视频分析平台，专为化学、物理、生物实验操作的智能识别与评价设计。',
    locale: 'zh_CN',
    type: 'website',
  },
  robots: {
    index: true,
    follow: true,
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  const isDev = process.env.COZE_PROJECT_ENV === 'DEV';

  return (
    <html lang="en">
      <body className={`antialiased`}>
        {isDev && <Inspector />}
        {children}
      </body>
    </html>
  );
}
