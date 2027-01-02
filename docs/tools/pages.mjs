// Links in the pages are file paths, so they also work on GitHub and in an editor.
// This file turns them into addresses of the site, and brings in the files that live outside docs/.
import fs from 'node:fs';
import path from 'node:path';
import { imageMetadata } from 'astro/assets/utils';

export const repository = 'https://github.com/WestboundAI/depth-pruning';

/** The tag that a published site describes. Only the workflow that publishes it sets this. */
export const ref = process.env.DOCS_REF;

/** The address of a file or folder on GitHub. */
export const onGitHub = (name, kind = 'blob') => `${repository}/${kind}/${ref || 'main'}/${encodeURI(name)}`;

/** The guides that stay beside their examples, and their pages here. */
const guides = {
  'examples/cnns/README.md': 'prune-your-model/classifiers.md',
  'examples/Yolov/README.md': 'prune-your-model/detectors.md',
  'examples/llms/README.md': 'prune-your-model/language-models.md',
  'examples/speech_models/README.md': 'prune-your-model/speech-models.md',
};

/** The images and videos outside docs/ that a page shows. */
const images = [
  'assets/video/depth-pruning.mp4',
  'assets/video/depth-pruning.webp',
  'assets/pipeline/overview.gif',
  'assets/pipeline/prune-reconnect.svg',
  'assets/custom-roots/custom-roots.gif',
  'assets/channel-choice/channel-choice.gif',
];

const repo = path.resolve(import.meta.dirname, '../..');
const pages = path.join(repo, 'docs/src/content/docs');
const served = path.join(repo, 'docs/public');
const guideOf = Object.fromEntries(Object.entries(guides).map(([guide, page]) => [path.join(pages, page), path.join(repo, guide)]));
const imageCopy = (image) => path.join(served, 'images', path.basename(image));

/** Copy the guides and the images into the site. Git ignores the copies. */
export function importFiles() {
  for (const [page, guide] of Object.entries(guideOf)) {
    const [, title, text] = fs.readFileSync(guide, 'utf8').match(/^# (.+)\n([^]*)$/);
    fs.mkdirSync(path.dirname(page), { recursive: true });
    fs.writeFileSync(page, `---\ntitle: ${JSON.stringify(title)}\n# Made from ${path.relative(repo, guide)}. Edit that file.\n---\n${text}`);
  }
  for (const image of images) {
    fs.mkdirSync(path.dirname(imageCopy(image)), { recursive: true });
    fs.copyFileSync(path.join(repo, image), imageCopy(image));
  }
}

/** The address of a file: its page, the file itself where the site serves it, or the file on GitHub. */
function address(file, base) {
  const name = path.relative(repo, file);
  const page = guides[name] ?? (file.startsWith(pages) ? path.relative(pages, file) : null);
  if (page) return base + page.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '/');
  const copy = images.includes(name) ? imageCopy(name) : file;
  if (copy.startsWith(served)) return base + path.relative(served, copy);
  return onGitHub(name, fs.statSync(file).isDirectory() ? 'tree' : 'blob');
}

function* walk(node) {
  for (const child of node.children ?? []) {
    yield [child, node];
    yield* walk(child);
  }
}

/** A Markdown plugin for all links and images. A path that leads nowhere stops the build. */
export const fileLinks = (base) => () => async (tree, { path: page }) => {
  const source = guideOf[page] ?? page;
  const at = path.relative(repo, source);
  for (const [node, parent] of [...walk(tree)]) {
    if (!['link', 'image', 'definition'].includes(node.type) || /^([a-z][a-z\d+.-]*:|#|\/)/i.test(node.url)) continue;
    const [target, anchor] = node.url.split('#');
    const file = path.resolve(path.dirname(source), decodeURI(target));
    if (!fs.existsSync(file)) throw new Error(`${at} links to ${node.url}, which does not exist`);
    node.url = address(file, base) + (anchor ? `#${anchor}` : '');
    if (node.type !== 'image') continue;
    const isVideo = parent.url?.endsWith('.mp4');
    const unlisted = [node, ...(isVideo ? [parent] : [])].find(({ url }) => url.startsWith(repository));
    if (unlisted) throw new Error(`${at} shows ${unlisted.url}: add it to the images in docs/tools/pages.mjs`);
    // The size keeps the page from jumping while it loads, and the link opens the image in full.
    const { width, height } = await imageMetadata(fs.readFileSync(file), file);
    if (isVideo) {
      // An image that links to a video becomes the video, which shows the image until it starts.
      const video = { src: parent.url, poster: node.url, ariaLabel: node.alt, width, height, autoPlay: true, muted: true, loop: true, playsInline: true, controls: true };
      Object.assign(parent, { type: 'video', children: [], data: { hName: 'video', hProperties: video } });
      continue;
    }
    node.data = { hProperties: { width, height } };
    if (parent.type !== 'link') parent.children.splice(parent.children.indexOf(node), 1, { type: 'link', url: node.url, children: [node] });
  }
};
