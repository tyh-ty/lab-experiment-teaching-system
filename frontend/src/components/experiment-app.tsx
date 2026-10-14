'use client';

import { useState } from 'react';
import Link from 'next/link';
import { SubjectId, SUBJECT_CONFIGS } from '@/lib/experiment-config';
import { HomePanel } from '@/components/panels/home-panel';
import { AnalysisPanel } from '@/components/panels/analysis-panel';
import { ManagePanel } from '@/components/panels/manage-panel';
import { SettingsPanel } from '@/components/panels/settings-panel';
import {
  Atom,
  FlaskConical,
  Microscope,
  ArrowLeft,
  Home as HomeIcon,
  ScanEye,
  Settings,
  ListChecks,
} from 'lucide-react';

const iconMap = { Atom, FlaskConical, Microscope } as const;

type TabId = 'home' | 'analysis' | 'manage' | 'settings';

const tabs: { id: TabId; label: string; icon: typeof HomeIcon }[] = [
  { id: 'home', label: '首页', icon: HomeIcon },
  { id: 'analysis', label: '实验分析', icon: ScanEye },
  { id: 'manage', label: '实验管理', icon: ListChecks },
  { id: 'settings', label: '系统设置', icon: Settings },
];

export function ExperimentApp({ subject }: { subject: SubjectId }) {
  const [activeTab, setActiveTab] = useState<TabId>('home');
  const [pendingTypeId, setPendingTypeId] = useState<string | null>(null);
  const [pendingCustom, setPendingCustom] = useState<{ id: string; name: string; description: string; steps: { name: string; actionType: string }[] } | null>(null);
  const config = SUBJECT_CONFIGS[subject];
  const SubjectIcon = iconMap[config.icon as keyof typeof iconMap];

  // 从首页点击预置实验卡片 → 直接进入实验分析并选中该实验
  const handleStartExperiment = (typeId: string) => {
    setPendingTypeId(typeId);
    setPendingCustom(null);
    setActiveTab('analysis');
  };

  // 从首页点击自定义实验卡片 → 直接进入实验分析并选中
  const handleStartCustomExperiment = (exp: { id: string; name: string; description: string; steps: { name: string; actionType: string }[] }) => {
    setPendingCustom(exp);
    setPendingTypeId('custom');
    setActiveTab('analysis');
  };

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className={`border-b ${config.colorBorder} ${config.colorBg} bg-opacity-50`}>
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <div className="flex h-16 items-center justify-between">
            <div className="flex items-center gap-3">
              <Link
                href="/"
                className="flex items-center gap-1.5 text-sm text-slate-600 transition-colors hover:text-slate-900"
              >
                <ArrowLeft className="h-4 w-4" />
                返回
              </Link>
              <div className="h-5 w-px bg-slate-300" />
              <div className="flex items-center gap-2">
                <div className={`flex h-8 w-8 items-center justify-center rounded-lg ${config.colorText} bg-white shadow-sm`}>
                  {SubjectIcon && <SubjectIcon className="h-5 w-5" />}
                </div>
                <span className="font-bold text-slate-900">{config.name}评价系统</span>
              </div>
            </div>
            <div className="hidden text-sm text-slate-500 lg:block">
              面向实验教学的具身感知-交互-评价系统
            </div>
          </div>
        </div>
      </header>

      {/* Tab Navigation */}
      <nav className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <div className="flex gap-1 overflow-x-auto">
            {tabs.map((tab) => {
              const isActive = activeTab === tab.id;
              const TabIcon = tab.icon;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`relative flex shrink-0 items-center gap-1.5 px-4 py-3 text-sm font-medium transition-colors ${
                    isActive
                      ? config.colorText
                      : 'text-slate-500 hover:text-slate-700'
                  }`}
                >
                  <TabIcon className="h-4 w-4" />
                  {tab.label}
                  {isActive && (
                    <span
                      className={`absolute bottom-0 left-0 right-0 h-0.5`}
                      style={{ backgroundColor: 'currentColor' }}
                    />
                  )}
                </button>
              );
            })}
          </div>
        </div>
      </nav>

      {/* Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <div key={activeTab} className="animate-fade-in-up">
          {activeTab === 'home' && (
            <HomePanel
              subject={subject}
              onStartExperiment={handleStartExperiment}
              onStartCustomExperiment={handleStartCustomExperiment}
            />
          )}
          {activeTab === 'analysis' && (
            <AnalysisPanel subject={subject} initialTypeId={pendingTypeId} initialCustom={pendingCustom} />
          )}
          {activeTab === 'manage' && <ManagePanel subject={subject} />}
          {activeTab === 'settings' && <SettingsPanel subject={subject} />}
        </div>
      </main>
    </div>
  );
}
