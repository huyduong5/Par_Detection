import path from 'node:path';
import {pathToFileURL} from 'node:url';
const d='/home/yue/.codex/plugins/cache/openai-primary-runtime/presentations/26.1117.11355/skills/presentations/container_tools';
const {finalizePresentation}=await import(pathToFileURL(path.join(d,'artifact_tool_utils.mjs')).href);
const workspaceDir=process.cwd();
await finalizePresentation({workspaceDir,
 candidatePath:path.resolve('tmp/cd-par-build/draft.pptx'),
 finalPath:path.resolve('output/pptx/Slide CD-PAR.pptx'),
 pythonExecutable:'/home/yue/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
 integrityValidatorPath:path.join(d,'inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(d,'inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000'],
 fontPolicy:{basis:'design',families:['Liberation Sans']},
 verifyArtifactToolImport:true,
 receiptPath:path.resolve('tmp/cd-par-build/final.validation.json')});
