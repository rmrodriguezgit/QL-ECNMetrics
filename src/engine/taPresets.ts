import rawPresets from '../../examples/ta_presets.json' with { type: 'json' };
import { APP_VERSION } from './catalog';
import type { ExampleMeta } from './examples';
import { Project } from './types';

interface RawTAPreset {
  id: string;
  module: string;
  title: string;
  category: string;
  description: string;
  tools: string[];
  project: Omit<Project, 'app_version'>;
}

export const TA_PRESETS: ExampleMeta[] = (rawPresets as unknown as RawTAPreset[]).map((item) => ({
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
