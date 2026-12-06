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
        console.warn(`ℹ️  Benchmark already exists for ${modelName} (${match.lmarenaModel.name}) with same rating (${match.benchmark.score}), no update needed`);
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

// Load the LMArena data from the downloaded JSON file
// If the file exists, load it from there.
// If not, try to download it from the LMArena API, but handle failures gracefully.
function loadLMArenaData(pathToJSONFile) {
  const jsonFilePath = path.resolve(pathToJSONFile);

  // Check if file exists first
  if (fs.existsSync(jsonFilePath)) {
    console.warn(`Loading LMArena data from ${jsonFilePath}`);
    const content = fs.readFileSync(jsonFilePath, 'utf8');
    return JSON.parse(content);
  }

  // File doesn't exist, try to download it
  console.warn(`LMArena data file not found at ${jsonFilePath}`);
  console.warn(`Attempting to download LMArena data from API...`);

  try {
    downloadLMArenaData(jsonFilePath);
    console.warn(`Successfully downloaded LMArena data to ${jsonFilePath}`);
    const content = fs.readFileSync(jsonFilePath, 'utf8');
    return JSON.parse(content);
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

// Fetch the data directly from LMArena API
// The endpoint returns React Server Component data that contains JSON
function downloadLMArenaData(pathToStoreJSONFile) {
  const { execSync } = require('child_process');

  // Use curl to fetch the RSC data
  const curlCommand = `curl -sL 'https://arena.ai/leaderboard/text' -H 'RSC: 1'`;

  try {
    const result = execSync(curlCommand, { encoding: 'utf8' });

    // Save the raw HTML response for debugging
    const htmlFilePath = path.resolve('./data/lmarena.html');
    fs.writeFileSync(htmlFilePath, result, 'utf8');
    console.warn(`Saved raw HTML response to ${htmlFilePath} for debugging`);

    // Parse the RSC response to extract JSON data
    const parsedData = parseRSCResponse(result);

    if (!parsedData) {
      throw new Error('Could not extract JSON data from RSC response');
    }

    // Store the extracted JSON
    fs.writeFileSync(pathToStoreJSONFile, JSON.stringify(parsedData, null, 2), 'utf8');
    console.warn(`Downloaded and stored LMArena data to ${pathToStoreJSONFile}`);
  } catch (error) {
    throw new Error(`Failed to download LMArena data: ${error.message}`);
  }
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
