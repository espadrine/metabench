// Process the LMArena benchmark data downloaded directly from the API.
// The data is fetched from https://lmarena.ai/leaderboard/text with RSC header.

const fs = require('fs');
const path = require('path');
const { normalizeModelName, isUnambiguousModelMatch, levenshteinDistance } = require('../lib/load-bench');

function main() {
  const lmarenaData = loadLMArenaData("./data/lmarena.json");
  const models = loadModelData();

  // Match LMArena models with our data models
  const modelMatches = matchBenchmarks(lmarenaData, models);

  // Filter matches using simple predicate functions
  const unambiguousModels = modelMatches.filter(isUnambiguousMatch);
  const ambiguousModels = modelMatches.filter(m => !isUnambiguousMatch(m));

  // Log summary
  logMatchSummary(modelMatches, unambiguousModels, ambiguousModels);

  // Update unambiguous matches
  updateUnambiguousModels(unambiguousModels, models);

  // Store ambiguous/unmatched models
  storeMissingBenchmarks(ambiguousModels, "./data/missing_lmarena_benchmarks.json");
}

// Match LMArena models with our data models and return match information
// Returns an array of match objects, each containing:
// {
//   lmarenaModel: {name, rating, metadata},  // Original LMArena model data
//   dataModel: model object or null,         // Matched model from our data, or null if no match
//   benchmark: {name, score, source},        // The LMArena benchmark to add
// }
function matchBenchmarks(lmarenaData, models) {
  // Get the benchmark name from the data (should be "text" for text arena)
  const benchmarkName = Object.keys(lmarenaData)[0];

  // First, filter out the models we want to ignore.
  const lmArenaModelNames = Object.keys(lmarenaData[benchmarkName]).filter(name => !ignoreModel(name));
  const textLMArenaData = lmArenaModelNames.map(name => ({
    name,
    rating: lmarenaData[benchmarkName][name].rating,
    metadata: lmarenaData[benchmarkName][name],
  }));

  // We now want the matching score of all the LMArena models against our model data.
  // It is a map from LMArena model name to our model.
  const modelMap = mapModels(textLMArenaData, models);

  const matches = [];

  console.warn(`Processing ${lmArenaModelNames.length} models from LMArena '${benchmarkName}' benchmark`);

  // Process each model in the benchmark
  for (const arenaModel of textLMArenaData) {
    // Check if this model exists in our current data
    const model = modelMap[arenaModel.name];

    const benchmarkFullName = `LMArena ${benchmarkName.charAt(0).toUpperCase() + benchmarkName.slice(1)}`;

    matches.push({
      lmarenaModel: arenaModel,
      dataModel: model,
      benchmark: {
        name: benchmarkFullName,
        score: Math.round(arenaModel.rating),
        source: "https://lmarena.ai/"
      },
    });
  }

  return matches;
}

// Map LMArena models to our data models.
// Return a map from LMArena model name to our model.
function mapModels(lmarenaData, models) {
  // 1. Compute the levenshtein distance for each possible mapping.
  // We create a list of {arenaModelName, modelName, distance}.
  const modelMappings = [];
  for (const arenaModel of lmarenaData) {
    const arenaNameNormalized = normalizeModelName(arenaModel.name);
    for (const model of models.models) {
      const modelNameNormalized = normalizeModelName(model.name);
      const distance = levenshteinDistance(arenaNameNormalized, modelNameNormalized);
      modelMappings.push({arenaModelName: arenaModel.name, modelName: model.name, distance});
    }
  }

  // 2. Assign known mappings.
  const modelMap = {};
  const assignedDataModels = new Set();
  for (const arenaModel of lmarenaData) {
    const knownMappingName = KNOWN_MODEL_MAPPINGS[arenaModel.name];
    if (knownMappingName) {
      const model = models.models.find(m => m.name === knownMappingName);
      if (model) {
        modelMap[arenaModel.name] = model;
        assignedDataModels.add(model.name);
      }
    }
  }

  // 3. Assign unambiguous mappings.
  for (const arenaModel of lmarenaData) {
    for (const model of models.models) {
      const notAlreadyMapped = !modelMap[arenaModel.name] && !assignedDataModels.has(model.name);
      if (isUnambiguousModelMatch(arenaModel, model, KNOWN_MODEL_MAPPINGS) && notAlreadyMapped) {
        modelMap[arenaModel.name] = model;
        assignedDataModels.add(model.name);
      }
    }
  }

  // 4. Assign the mapping with the best levenshtein match, then iterate mappings.
  const sortedModelMappings = modelMappings.sort((a, b) => a.distance - b.distance);
  for (const mapping of sortedModelMappings) {
    const arenaModelName = mapping.arenaModelName;
    const modelName = mapping.modelName;

    // If these models are already mapped, skip.
    if (modelMap[arenaModelName] || assignedDataModels.has(modelName)) {
      continue;
    }

    // Assign the mapping
    const model = models.models.find(m => m.name === modelName);
    modelMap[arenaModelName] = model;
  }

  return modelMap;
}

// Known model name mappings for cases where LMArena and our data use different naming conventions
const KNOWN_MODEL_MAPPINGS = {
  // LMArena name: Our data name
  // Insert the latest at the top.
  "gemini-4-neon-high": "Gemini 4 Neon",
  "gpt-6.2-sol-max": "GPT-6.2 Sol",
  "gpt-6.2-astra-max": "GPT-6.2 Astra",
  "gemini-4-hydrogen-high": "Gemini 4 Hydrogen",
  "claude-fable-5.2-max": "Claude Fable 5.2",
  "gemini-4-carbon-high": "Gemini 4 Carbon",
  "gpt-6.1-terra-max": "GPT-6.1 Terra",
  "kimi-k3.1-pro-max": "Kimi K3.1 Pro",
  "gemini-4-argon-high": "Gemini 4 Argon",
  "gpt-6.1-sol-max": "GPT-6.1 Sol",
  "claude-opus-5.5-high": "Claude Opus 5.5",
  "gpt-6-luna-max": "GPT-6 Luna",
  "gpt-6-sol-max": "GPT-6 Sol",
  "grok-4.7-xhigh": "Grok 4.7",
  "gpt-6-astra-max": "GPT-6 Astra",
  "gemini-3.8-flash-high": "Gemini 3.8 Flash",
  "muse-spark-1.3-max": "Muse Spark 1.3",
  "claude-fable-5.1-max": "Claude Fable 5.1",
  "glm-5.3-max": "GLM-5.3",
  "gemini-3.7-flash-high": "Gemini 3.7 Flash",
  "grok-4.6-high": "Grok 4.6",
  "muse-spark-1.2-xhigh": "Muse Spark 1.2",
  "kimi-k2.5-thinking": "Kimi K2.5",
  "inkling-2-mini": "Inkling 2 Mini",
  "nvidia-nemotron-3-nano-30b-a3b-bf16": "Nemotron 3 Nano 30B A3B",
  "nvidia-nemotron-3-super-120b-a12b": "Nemotron 3 Super",
  "mimo-v2.5": "MiMo-V2.5",
  "mimo-v2.5-pro": "MiMo-V2.5-Pro",
  "mimo-v2-flash (thinking)": "MiMo-V2-Flash",
  "qwen3.8-max-0902": "Qwen3.8-Max-0902",
  "claude-fable-5-1": "Claude Fable 5.1",
  "claude-mythos-5-1": "Claude Mythos 5.1",
  "glm-5.3-flash": "GLM-5.3-Flash",
  "olmo-3-32b-think": "Olmo-3-32B-Think",
  "olmo-3.1-32b-think": "Olmo-3.1-32B-Think",
  "olmo-3.1-32b-instruct": "Olmo-3.1-32B-Instruct",
  "inkling-small": "Inkling Small",
  "inkling": "Inkling",
  "claude-opus-5-max": "Claude Opus 5 max",
  "claude-opus-5-high": "Claude Opus 5 high",
  "gemini-3.6-flash": "Gemini 3.6 Flash",
  "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
  "grok-4.5": "Grok 4.5",
  "muse-spark-1.1": "Muse Spark 1.1",
  "kimi-k3-max": "Kimi K3",
  "gpt-5.6-sol-xhigh": "GPT-5.6 Sol xhigh",
  "gpt-5.6-terra-xhigh": "GPT-5.6 Terra xhigh",
  "gpt-5.6-luna-xhigh": "GPT-5.6 Luna xhigh",
  "claude-sonnet-4-20250514-thinking-32k": "Claude Sonnet 4 Thinking",
  "claude-opus-4-20250514-thinking-16k": "Claude Opus 4 Thinking",
  "claude-opus-4-5-20251101-thinking-32k": "Claude Opus 4.5 Thinking",
  "claude-3-5-sonnet-20241022": "Claude 3.5 Sonnet (new)",
  "claude-3-5-sonnet-20240620": "Claude 3.5 Sonnet",
  "claude-haiku-4-5-20251001": "Claude Haiku 4.5 Thinking",
  "claude-3-7-sonnet-20250219-thinking-32k": "Claude Sonnet 3.7 Thinking",
  "claude-3-7-sonnet-20250219": "Claude Sonnet 3.7",
  "claude-sonnet-5-high": "Claude Sonnet 5 Thinking",
  "claude-opus-4-1-20250805-thinking-16k": "Claude Opus 4.1 Thinking",
  "claude-opus-4-7": "Claude Opus 4.7",
  "claude-opus-4-7-thinking": "Claude Opus 4.7 Thinking",
  "claude-opus-4-8": "Claude Opus 4.8",
  "claude-opus-4-8-thinking": "Claude Opus 4.8 Thinking",
  "claude-fable-5": "Claude Fable 5 Thinking",
  "gpt-4o-2024-05-13": "GPT-4o",
  "gpt-5.1": "GPT-5.1 High",
  "gpt-5.2-high": "GPT-5.2 xhigh",
  "gpt-5.4-high": "GPT-5.4",
  "gpt-5.5": "GPT-5.5 none",
  "gpt-5.5-high": "GPT-5.5 high",
  "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
  "gemini-3.1-flash-lite-preview": "Gemini 3.1 Flash-Lite",
  "gemini-3.5-flash": "Gemini 3.5 Flash",
  "command-r": "Command-R",
  "command-r-plus": "Command-R+",
  "ernie-5.0-0110": "ERNIE 5",
  "gemma-4-26b-a4b": "Gemma 4 26B-A4B",
  "gemma-4-31b": "Gemma 4 31B",
  "qwen3.5-27b": "Qwen3.5-27B",
  "qwen3.5-35b-a3b": "Qwen3.5-35B-A3B",
  "qwen3.5-397b-a17b": "Qwen3.5-397B-A17B Reasoning",
  "qwen3.6-plus": "Qwen3.6-Plus",
  "deepseek-v4-flash": "DeepSeek V4 Flash Non-Think",
  "deepseek-v4-flash-thinking": "DeepSeek V4 Flash",
  "deepseek-v4-pro": "DeepSeek V4 Pro Non-Think",
  "deepseek-v4-pro-thinking": "DeepSeek V4 Pro",
  "glm-5.1": "GLM-5.1",
  "glm-5.2 (max)": "GLM-5.2",
  "kimi-k2.6": "Kimi K2.6",
  "grok-4.2": "Grok 4.2",
  "grok-4.20-beta1": "Grok 4.2",
  "grok-4.3": "Grok 4.3",
  "minimax-m2.7": "MiniMax M2.7",
  "minimax-m3": "MiniMax M3",
  "mistral-medium-3.5": "Mistral Medium 3.5",
  "muse-spark": "Muse Spark",
  "deepseek-v4.1-flash-20260910-max": "DeepSeek V4.1 Flash",
  "kimi-k2-preview-0905": "Kimi K2 0905",
  "llama-3.3-70b-instruct": "Llama 3.3 Instruct 70B",
  "mistral-7b-instruct": "Mistral 7B",
  "llama-3.2-1b-instruct": "Llama 3.2 Instruct 1B",
  "llama-3.2-3b-instruct": "Llama 3.2 Instruct 3B",
  "llama-3.1-8b-instruct": "Llama 3.1 Instruct 8B",
  "llama-3.1-70b-instruct": "Llama 3.1 Instruct 70B",
  "llama-3-8b-instruct": "Llama 3 Instruct 8B",
  "llama-3-70b-instruct": "Llama 3 Instruct 70B",
  "gemma-3-4b-it": "Gemma 3 4B Instruct",
  "gemma-3-12b-it": "Gemma 3 12B Instruct",
  "gemma-3-27b-it": "Gemma 3 27B Instruct",
  "gemma-2-2b-it": "Gemma 2 2B",
  "gemma-2-9b-it": "Gemma 2 9B",
  "gemma-2-27b-it": "Gemma 2 27B",
  "gemma-2b-it": "Gemma 1 2B",
  "gemma-7b-it": "Gemma 1 7B",
};

const MODEL_PREFIXES_TO_IGNORE = [
  // Ignore for now, reconsider later as we add new companies etc.
  "amazon-",
  "c4ai-aya-expanse-",
  "chatglm",

  // Ignore forever.
  "gpt-4o-2024-08-06",
  "chatgpt-4o-latest-20250326",
  "athene-",
  "alpaca-13b",
];

function ignoreModel(modelName) {
  for (const prefix of MODEL_PREFIXES_TO_IGNORE) {
    if (modelName.startsWith(prefix)) {
      return true;
    }
  }
  return false;
}

// Check if a match is unambiguous (for auto-update)
// Uses isUnambiguousModelMatch to determine if the match is clear
function isUnambiguousMatch(match) {
  if (!match.dataModel) {
    return false;
  }

  return isUnambiguousModelMatch(match.lmarenaModel, match.dataModel, KNOWN_MODEL_MAPPINGS);
}

// Convert match objects to the format expected for storage
function convertMatchToStorageFormat(match) {
  const modelBase = match.dataModel ? {
    // Use the dataModel directly when it exists
    ...match.dataModel
  } : {
    // Fallback for cases where no dataModel exists
    name: null,
    company: match.lmarenaModel.metadata.modelOrganization || '',
    url: match.lmarenaModel.metadata.modelUrl || '',
    release_date: '',
    capabilities: { input: [], output: [] }
  };

  return {
    lmarena_name: match.lmarenaModel.name,
    ...modelBase,
    benchmarks: [match.benchmark],
    lmarena_metadata: match.lmarenaModel.metadata
  };
}



// Find the file path for a given model name by searching through all model files
function findModelFilePath(modelName, models) {
  // First, try to find the model in the loaded models
  const model = models.models.find(m => m.name === modelName);

  if (!model) {
    return null;
  }

  // Get the company name and try to find the corresponding file
  const company = model.company || 'unknown';
  // Handle special cases like "Z.ai" -> "zai"
  const companyFileName = company.toLowerCase().replace(/\s+/g, '').replace(/\./g, '');
  const filePath = `./data/models/${companyFileName}.json`;

  // Check if the file exists
  if (fs.existsSync(filePath)) {
    return filePath;
  }

  // If company-based file doesn't exist, search through all model files
  const modelsDir = './data/models/';
  const files = fs.readdirSync(modelsDir);
  for (const file of files) {
    if (file.endsWith('.json')) {
      const fullPath = path.join(modelsDir, file);
      const content = fs.readFileSync(fullPath, 'utf8');
      const data = JSON.parse(content);

      // Check if this model is in this file
      if (data.models && data.models.some(m => m.name === modelName)) {
        return fullPath;
      }
    }
  }

  return null;
}



// Update model files with new LMArena benchmarks for unambiguous matches
function updateUnambiguousModels(unambiguousModels, models) {
  if (unambiguousModels.length === 0) {
    console.warn('No unambiguous model matches to update.');
    return;
  }

  let updatedCount = 0;

  for (const match of unambiguousModels) {
    const modelName = match.dataModel.name;
    const filePath = findModelFilePath(modelName, models);

    if (!filePath || !fs.existsSync(filePath)) {
      console.warn(`⚠️  Model file not found for ${modelName}: ${filePath}`);
      continue;
    }

    // Read the existing model file
    const fileContent = fs.readFileSync(filePath, 'utf8');
    const modelData = JSON.parse(fileContent);

    // Find the specific model in the file
    const modelToUpdate = modelData.models.find(m => m.name === modelName);

    if (!modelToUpdate) {
      console.warn(`⚠️  Model ${modelName} not found in file ${filePath}`);
      continue;
    }

    // Check if benchmark already exists
    const existingBenchmarkIndex = modelToUpdate.benchmarks.findIndex(
      b => b.name === match.benchmark.name
    );

    if (existingBenchmarkIndex >= 0) {
      // Benchmark exists - update it if the rating is different
      const existingBenchmark = modelToUpdate.benchmarks[existingBenchmarkIndex];
      if (existingBenchmark.score !== match.benchmark.score) {
        modelToUpdate.benchmarks[existingBenchmarkIndex] = match.benchmark;
        console.warn(`🔄 Updated existing benchmark for ${modelName} (${match.lmarenaModel.name}): ${existingBenchmark.score} → ${match.benchmark.score}`);
      } else {
        continue;
      }
    } else {
      // Add the new benchmark
      modelToUpdate.benchmarks.push(match.benchmark);
      console.warn(`✅ Added new benchmark for ${modelName} (${match.lmarenaModel.name}): ${match.benchmark.score}`);
    }

    // Write the updated data back to the file
    fs.writeFileSync(filePath, JSON.stringify(modelData, null, 2), 'utf8');
    updatedCount++;

  }

  console.warn(`📊 Successfully updated ${updatedCount} model files with LMArena benchmarks`);
}

// Store the missing benchmarks into outputFilePath as JSON.
// If the file exists, overwrite it.
// Accepts the new format: array of match objects
function storeMissingBenchmarks(missingBenchmarks, outputFilePath) {
  const outputPath = path.resolve(outputFilePath);

  // Convert match objects to storage format
  const modelsToStore = missingBenchmarks
    .map(convertMatchToStorageFormat)
    .sort((a, b) => a.lmarena_name.localeCompare(b.lmarena_name));

  const sortedBenchmarks = { models: modelsToStore };

  fs.writeFileSync(outputPath, JSON.stringify(sortedBenchmarks, null, 2), 'utf8');
  console.warn(`Stored ${modelsToStore.length} models with ambiguous/unmatched benchmarks to ${outputPath}`);
}

// Load the LMArena data from the JSON file, downloading it first if missing.
function loadLMArenaData(pathToJSONFile) {
  const jsonFilePath = path.resolve(pathToJSONFile);

  if (!fs.existsSync(jsonFilePath)) {
    console.warn(`LMArena data file not found at ${jsonFilePath}, downloading...`);

    try {
      downloadLMArenaData(jsonFilePath);
      console.warn(`Successfully downloaded LMArena data to ${jsonFilePath}`);
    } catch (error) {
      console.error(`❌ Failed to download LMArena data: ${error.message}`);
      console.error(`📋 To use this script, you need to provide LMArena data in JSON format.`);
      console.error(`📁 Expected file location: ${jsonFilePath}`);
      console.error(`📝 Expected format: {"text": {"model-name": {"rating": number, ...}}}`);
      console.error(`🌐 You can try to download it manually from https://lmarena.ai/leaderboard/text`);
      console.error(`   or create a sample file with the expected format.`);
      process.exit(1);
    }
  }

  console.warn(`Loading LMArena data from ${jsonFilePath}`);
  return JSON.parse(fs.readFileSync(jsonFilePath, 'utf8'));
}

// Download the latest LMArena leaderboard data.
//
// lmarena.ai redirects to arena.ai and sits behind Cloudflare, so its HTML and
// RSC endpoints cannot be fetched with curl. The arena authors publish the same
// leaderboard as a Hugging Face dataset (lmarena-ai/leaderboard-dataset), with
// one "latest" snapshot per arena. The Hugging Face datasets server serves those
// rows as JSON, which avoids needing a parquet reader here.
//
// The rows are stored in the format this loader expects:
//   {"text": {"<model-slug>": {rating, ratingUpper, ratingLower, ...}}}
// The slugs are derived from the display names, in the same form the data file
// already uses, so that KNOWN_MODEL_MAPPINGS and the name matching still apply.
const LMARENA_DATASET = 'lmarena-ai/leaderboard-dataset';
// The datasets server filters server-side: the text arena has ~7000 rows (one
// per category), and only the "overall" rows are wanted.
const LMARENA_ROWS_URL = 'https://datasets-server.huggingface.co/filter';
const LMARENA_WHERE = '"category"=\'overall\'';
const LMARENA_ARENAS = ['text'];

function downloadLMArenaData(pathToStoreJSONFile) {
  const data = {};

  for (const arena of LMARENA_ARENAS) {
    let rows;
    try {
      rows = downloadLMArenaRows(arena);
    } catch (error) {
      // Fall back to an RSC snapshot saved earlier in data/lmarena.html.
      const snapshotPath = path.resolve('./data/lmarena.html');
      if (!fs.existsSync(snapshotPath)) {
        throw error;
      }
      console.warn(`Using the saved RSC snapshot in ${snapshotPath} instead`);
      const snapshot = parseRSCResponse(fs.readFileSync(snapshotPath, 'utf8'));
      if (!snapshot) {
        throw error;
      }
      data[arena] = snapshot[arena] || Object.values(snapshot)[0];
      continue;
    }
    if (rows.length === 0) {
      throw new Error(`The ${arena} arena of ${LMARENA_DATASET} returned no rows`);
    }

    const arenaData = {};
    for (const row of rows) {
      if (row.category && row.category !== 'overall') continue;
      if (typeof row.rating !== 'number') continue;

      const slug = slugifyModelName(row.model_name);
      arenaData[slug] = {
        rating: Math.round(row.rating),
        modelOrganization: prettifyOrganization(row.organization),
        ratingUpper: typeof row.rating_upper === 'number' ? Math.round(row.rating_upper) : null,
        ratingLower: typeof row.rating_lower === 'number' ? Math.round(row.rating_lower) : null,
        license: row.license || '',
        modelUrl: ''
      };
    }
    data[arena] = arenaData;
    console.warn(`Downloaded ${Object.keys(arenaData).length} models from the LMArena '${arena}' arena`);
  }

  fs.writeFileSync(pathToStoreJSONFile, JSON.stringify(data, null, 2), 'utf8');
  console.warn(`Stored LMArena data to ${pathToStoreJSONFile}`);
}

// Download every overall row of one arena of the leaderboard dataset, a page at
// a time.
function downloadLMArenaRows(arena) {
  const pageSize = 100;
  const rows = [];
  for (let offset = 0; ; offset += pageSize) {
    const url = `${LMARENA_ROWS_URL}?dataset=${encodeURIComponent(LMARENA_DATASET)}`
      + `&config=${encodeURIComponent(arena)}&split=latest`
      + `&where=${encodeURIComponent(LMARENA_WHERE)}&offset=${offset}&length=${pageSize}`;
    const payload = fetchJSON(url);
    const batch = (payload && payload.rows) || [];
    for (const item of batch) rows.push(item.row);
    if (batch.length < pageSize) break;
    sleep(1000);
  }
  return rows;
}

// Fetch JSON with retries: the datasets server rate-limits bursts with a 429
// that can outlast a short backoff.
function fetchJSON(url, attempts = 6) {
  const { execFileSync } = require('child_process');
  let lastError;
  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      const body = execFileSync('curl', ['-sSfL', '--max-time', '120', '-H', 'User-Agent: metabench', url], {
        encoding: 'utf8',
        maxBuffer: 64 * 1024 * 1024
      });
      return JSON.parse(body);
    } catch (error) {
      lastError = error;
      sleep(5000 * Math.pow(2, attempt));
    }
  }
  throw new Error(`Could not download ${url}: ${lastError && lastError.message}`);
}

function sleep(milliseconds) {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, milliseconds);
}

// Turn a leaderboard display name into the slug form the data file uses,
// eg. "Claude Opus 5.5 (High)" into "claude-opus-5.5-high".
function slugifyModelName(name) {
  return name.toLowerCase()
    .replace(/\s*\(/g, '-')
    .replace(/\)/g, '')
    .replace(/[^a-z0-9.+_-]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '');
}

// The dataset lower-cases organizations ("google"); the data files use the
// organization's own spelling.
const ORGANIZATION_NAMES = {
  ai2: 'Ai2',
  anthropic: 'Anthropic',
  deepseek: 'DeepSeek',
  google: 'Google',
  ibm: 'IBM',
  minimax: 'MiniMax',
  nvidia: 'Nvidia',
  openai: 'OpenAI',
  'x-ai': 'xAI',
  'z.ai': 'Z.ai'
};

function prettifyOrganization(organization) {
  if (!organization) return '';
  const known = ORGANIZATION_NAMES[organization.toLowerCase()];
  if (known) return known;
  return organization.replace(/(^|[\s-])\S/g, character => character.toUpperCase());
}

// Parse React Server Component response to extract JSON data
// The RSC response contains JSON data embedded in the response
function parseRSCResponse(rscResponse, isFallback = false) {
  // Extract arena slug to use as benchmark name
  const arenaPattern = /"arena"\s*:\s*\{[\s\S]*?"slug"\s*:\s*"([^"]+)"[\s\S]*?\}/;
  const arenaMatch = rscResponse.match(arenaPattern);
  const benchmarkName = arenaMatch ? arenaMatch[1] : "text"; // Default to "text" if not found

  // Extract the complete leaderboard data from the leaderboard entries array
  const leaderboardPattern = /"leaderboard"\s*:\s*\{[\s\S]*?"entries"\s*:\s*(\[[\s\S]*?\])[\s\S]*?\}/;
  const leaderboardMatch = rscResponse.match(leaderboardPattern);

  if (leaderboardMatch) {
    const entriesStr = leaderboardMatch[1];
    // Clean up the JSON string (remove trailing commas, etc.)
    const cleaned = entriesStr.replace(/,\s*\}/g, '}').replace(/,\s*\]/g, ']');
    const entries = JSON.parse(cleaned);

    if (Array.isArray(entries) && entries.length > 0) {
      console.warn(`Successfully extracted ${entries.length} models from leaderboard entries`);

      // Convert entries to the expected format with all available fields
      const fullData = {};
      for (const entry of entries) {
        if (entry.modelDisplayName && entry.rating !== undefined) {
          fullData[entry.modelDisplayName] = {
            rating: Math.round(entry.rating),
            modelOrganization: entry.modelOrganization || '',
            ratingUpper: entry.ratingUpper !== undefined ? Math.round(entry.ratingUpper) : null,
            ratingLower: entry.ratingLower !== undefined ? Math.round(entry.ratingLower) : null,
            license: entry.license || '',
            modelUrl: entry.modelUrl || '',
            // Include any other fields that might be useful
            ...(entry.modelName && { modelName: entry.modelName }),
            ...(entry.modelId && { modelId: entry.modelId }),
            ...(entry.arenaId && { arenaId: entry.arenaId }),
            ...(entry.leaderboardId && { leaderboardId: entry.leaderboardId })
          };
        }
      }

      return { [benchmarkName]: fullData };
    }
  }

  // If extraction fails and we haven't tried fallback yet, check if there's a saved HTML response file
  if (!isFallback) {
    const htmlFilePath = path.resolve('./data/lmarena.html');
    if (fs.existsSync(htmlFilePath)) {
      console.warn('⚠️  Using saved HTML response from data/lmarena.html as fallback');
      const savedResponse = fs.readFileSync(htmlFilePath, 'utf8');
      return parseRSCResponse(savedResponse, true); // Mark as fallback to prevent infinite recursion
    }
  }

  // If extraction fails, log the response for debugging
  console.warn('RSC Response (first 1000 chars):', rscResponse.substring(0, 1000));
  return null;
}

// Load the data from aggregated company model files
function loadModelData() {
  const { loadModels } = require('../lib/load-models');
  return loadModels();
}

// Log summary of the matching results
function logMatchSummary(modelMatches, unambiguousModels, ambiguousModels) {
  const existingBenchmarks = modelMatches.filter(m => m.dataModel && m.dataModel.benchmarks.some(b => b.name === m.benchmark.name)).length;
  console.warn(`📊 Summary:`);
  console.warn(`   Total LMArena models processed: ${modelMatches.length}`);
  console.warn(`   Unambiguous matches (will auto-update/add): ${unambiguousModels.length}`);
  console.warn(`   Ambiguous/unmatched (need manual review): ${ambiguousModels.length}`);
  console.warn(`   Existing benchmarks (will be updated if rating changed): ${existingBenchmarks}`);
}

// Export functions for testing
if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    isUnambiguousMatch,
    isUnambiguousModelMatch
  };
  // Only run main() when executed directly, not when required as a module
  if (require.main === module) {
    main();
  }
}
