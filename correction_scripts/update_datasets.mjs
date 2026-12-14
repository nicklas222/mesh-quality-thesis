import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Workbook } from '@oai/artifact-tool';

const task = path.dirname(fileURLToPath(import.meta.url));
if (process.argv.includes('--discover')) {
  throw new Error('CSV export is not documented by the API; export inspected cell values with a CSV serializer.');
}

// CSV-only dataset editing: no Excel workbook or presentation format is exported.
const plan = JSON.parse(await fs.readFile(path.join(task, 'edit_plan.json'), 'utf8'));
const previewOnly = process.argv.includes('--preview-before');
async function preview(after) {
  const wb = Workbook.create();
  const sheet = wb.worksheets.add('Sample');
  sheet.showGridLines = false;
  const headers = ['Geometry', 'Volume (mm3)', 'Count cells filled', 'Body area / BBox area'];
  const rows = plan.profiles.map(row => [row.geometry, after ? Number(row.new_volume) : 'Missing',
      after ? row.filled_counts : 0, after ? Number(row.ratio) : 'Not yet added']);
  sheet.getRange('A1:D7').values = [headers, ...rows];
  sheet.getRange('A1:D7').format.font.name = 'Arial';
  sheet.getRange('A1:D7').format.font.size = 11;
  sheet.getRange('A1:D1').format.fill = '#263d50';
  sheet.getRange('A1:D1').format.font.color = '#ffffff';
  sheet.getRange('A1:D1').format.font.bold = true;
  sheet.getRange('A1:D1').format.rowHeight = 34;
  sheet.getRange('A2:D7').format.rowHeight = 26;
  sheet.getRange('A1:D7').format.columnWidth = 25;
  sheet.getRange('B2:B7').setNumberFormat('0.000000');
  sheet.getRange('D2:D7').setNumberFormat('0.000000');
  const blob = await wb.render({ sheetName: 'Sample', range: 'A1:D7', scale: 1.5, format: 'png' });
  await fs.writeFile(path.join(task, after ? 'sample_after.png' : 'sample_before.png'),
                    new Uint8Array(await blob.arrayBuffer()));
}
if (previewOnly) {
  await preview(false);
  console.log('Source sample rendered for review.');
  process.exit(0);
}
function csvField(value) {
  const text = value === null || value === undefined ? '' : String(value);
  return /[",\n\r]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}
for (const spec of plan.datasets) {
  const wb = await Workbook.fromCSV((await fs.readFile(spec.source, 'utf8')).replace(/^\uFEFF/, ''), { sheetName: 'Dataset' });
  const sheet = wb.worksheets.getItem('Dataset');
  const values = sheet.getRangeByIndexes(0, 0, spec.sourceRows + 1, spec.sourceColumns).values;
  if (JSON.stringify(values[0]) !== JSON.stringify(spec.sourceHeaders)) throw new Error('Source schema changed');
  const rows = spec.rowIndexes.map(index => values[index + 1].map(value => value ?? ''));
  for (const change of spec.changes) {
    if (rows[change.row][change.column] !== change.old) throw new Error(`Unexpected old value in ${spec.name}`);
    rows[change.row][change.column] = change.value;
  }
  rows.forEach((row, i) => row.push(spec.newFeatureValues[i]));
  const headers = [...spec.sourceHeaders, plan.newFeature];
  // Every retained source cell remains a CSV string, preserving its numeric precision.
  sheet.getUsedRange().clear({ applyTo: 'contents' });
  sheet.getRangeByIndexes(0, 0, rows.length + 1, headers.length).values = [headers, ...rows];
  await fs.mkdir(path.dirname(spec.output), { recursive: true });
  const exported = sheet.getRangeByIndexes(0, 0, rows.length + 1, headers.length).values;
  const text = exported.map(row => row.map(csvField).join(',')).join('\n') + '\n';
  await fs.writeFile(spec.output, text, 'utf8');
  console.log(`${spec.name}: ${rows.length} rows, ${spec.changes.length} corrected cells, new feature populated.`);
}
await preview(true);
