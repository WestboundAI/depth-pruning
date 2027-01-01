import { unified } from '@astrojs/markdown-remark';
import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';
import { fileLinks, importFiles, ref, repository } from './tools/pages.mjs';

importFiles();

// '/' at an address of its own, '/depth-pruning/' at westboundai.github.io/depth-pruning.
const base = (process.env.BASE ?? '').replace(/\/*$/, '/');
/** A group of the menu. Each entry is a page or a group of its own. */
const group = (label, entries) => ({
  label,
  items: Object.entries(entries).map(([label, entry]) => (typeof entry === 'string' ? { label, slug: entry } : group(label, entry))),
});

export default defineConfig({
  base,
  site: process.env.DOCS_SITE || undefined,
  devToolbar: { enabled: false },
  markdown: { processor: unified({ remarkPlugins: [fileLinks(base)] }) },
  integrations: [
    starlight({
      title: 'Depth Pruning',
      description: 'Depth Pruning removes whole layers, blocks and residual branches from PyTorch models.',
      social: [
        { icon: 'github', label: 'Depth Pruning on GitHub', href: repository },
        { icon: 'email', label: 'Contact', href: 'mailto:contact@westboundai.org' },
      ],
      // Search engines list the published site only.
      head: ref ? [] : [{ tag: 'meta', attrs: { name: 'robots', content: 'noindex' } }],
      customCss: ['./src/style.css'],
      routeMiddleware: './src/routeData.ts',
      components: { Footer: './src/Footer.astro' },
      // Long commands and printed results wrap. Python keeps its lines.
      expressiveCode: { defaultProps: { frame: 'none', overridesByLang: { 'bash,text': { wrap: true } } } },
      sidebar: [
        group('Get started', {
          Introduction: 'index',
          'Quick start': 'get-started/quick-start',
          Installation: 'get-started/installation',
          'How it works': 'get-started/how-it-works',
        }),
        group('Prune your model', {
          Classifiers: 'prune-your-model/classifiers',
          Detectors: 'prune-your-model/detectors',
          'Language models': 'prune-your-model/language-models',
          'Speech models': 'prune-your-model/speech-models',
          'Your own model': 'prune-your-model/your-own-model',
        }),
        group('Guides', {
          'Choose a score': 'guides/choose-a-score',
          Calibration: 'guides/calibration',
          'Custom roots': 'guides/custom-roots',
          'Fine-tune and save': 'guides/fine-tune-and-save',
        }),
        group('Benchmarks', {
          Overview: 'benchmarks',
          'Importance methods': 'benchmarks/importance-methods',
          'By model type': {
            CNNs: 'benchmarks/cnns',
            YOLO: 'benchmarks/yolo',
            'Language models': 'benchmarks/language-models',
            Speech: 'benchmarks/speech',
          },
          'Which channels go': 'benchmarks/channels',
          'Addition vs transform groups': 'benchmarks/whole-branches-vs-parts',
          'Run the benchmarks': 'benchmarks/run',
        }),
        group('Reference', {
          DepthPruner: 'reference/depth-pruner',
          Scorers: 'reference/scorers',
          Extensions: 'reference/extensions',
          Metrics: 'reference/metrics',
          Troubleshooting: 'reference/troubleshooting',
        }),
      ],
    }),
  ],
});
