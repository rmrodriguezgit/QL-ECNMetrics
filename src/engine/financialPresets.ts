import rawPresets from '../../examples/financial_presets.json' with { type: 'json' };
import { APP_VERSION } from './catalog';
import type { ExampleMeta } from './examples';
import { Project } from './types';

interface RawFinancialPreset {
  id: string;
  module: string;
  title: string;
  category: string;
  description: string;
  tools: string[];
  project: Omit<Project, 'app_version'>;
}

export const FINANCIAL_PRESETS: ExampleMeta[] = (rawPresets as unknown as RawFinancialPreset[]).map((item) => ({
  id: item.id,
  module: item.module,
  title: item.title,
  category: item.category,
  description: item.description,
  tools: item.tools,
  project: {
    ...item.project,
    app_version: APP_VERSION,
  } as Project,
}));
