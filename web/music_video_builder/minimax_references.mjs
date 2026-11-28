import { makeEditorImageUrl } from "./comfy_api.mjs";
import { escapeHtml, makeButton, normalizeProjectVideoEngine, toast } from "./controls.mjs";
import { rtvReferenceImagePayload } from "./image_references.mjs";
import { hasReferenceImage } from "./llm_runner.mjs";
import { normalizeMiniMaxH3Mode, normalizeMiniMaxH3Pipeline } from "./minimax_h3.mjs";
import { loadRefmodLibrary, syncRefmodCards } from "./refmod_card.mjs";
import { applySceneItemUsers, assignLabels, clipSceneEnd, clothingChoices, composeRefmodItems, sceneSubjectCards, tokenStatusText } from "./refmod_labels.mjs";
import { openScenePackParts } from "./refpack_scene_parts.mjs";
import { expandSubjectReferencesForRender, normalizeFluxReferenceBuilder } from "./reference_data.mjs";
import { mediaPathKey } from "./timeline_state.mjs";

// The most Reference Builder images (or RefMods in the RefMod pipeline) one scene sends. H3 takes nine images in all, so the
// scene start frame, end frame and continuity frame share the ninth slot with the references and never raise this number.
export const MAX_SCENE_REFERENCES = 8;

export function referenceBuilderSubjectHasImage(item = {}) {
  const image = item?.image || item || {};
  return Boolean(String(image.path || "").trim() || String(image.data || "").trim());
}

export function createMiniMaxReferences({
  activeSegment, autoSaveSessionQuiet, currentVideoMode, firstLastFrameResolvedEndImageSource,
  logicalExtraSubjectsForScene, logicalReferenceSubjects, logicalSubjectIdsForScene,
  miniMaxH3ContinuityReferenceReserved, miniMaxH3ImageReferencePromptItems, miniMaxH3ModeForSegment,
  miniMaxH3SceneImageIsPromptInspiration, miniMaxH3SettingsForSegment, miniMaxH3StartFrameCharacterInfluenceForSegment,
  openReferenceBuilderTargetChooser, pushHistory, requireActiveSegment, rtvReferenceBehaviorForSegment,
  rtvSceneImageAnchorPayload, sceneDisplayName, sceneReferenceMapValue, segmentImageSource, segmentIndexInfo,
  state, syncMiniMaxReferenceButtons, updateMiniMaxPromptCharacterStatus, hasLockedVideo, normalizeSegments, render,
}) {
  // Make a scene as long as a movement clip. The next scene starts where this one now ends.
  function matchSceneToClip(segment, frames) {
    if (state.timingFrozen || hasLockedVideo(segment)) {
      toast("This scene's timing is locked. Unlock the timing, or remove its video, to change its length.", true);
      return;
    }
    pushHistory();
    const end = clipSceneEnd(segment.start, frames);
    segment.end = end;
    normalizeSegments(segment);
    render();
    autoSaveSessionQuiet?.("scene length");
    if (Math.abs(Number(segment.end) - end) > 0.02) toast("The next scene limits this one. Move or lengthen the next scene first.", true);
  }

  function referenceBuilderSubjectItemsForSegment(refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder), segment = activeSegment()) {
    const normalizedRefs = normalizeFluxReferenceBuilder(refs);
    const rtvAutoUse = currentVideoMode() === "rtv" && (
      referenceBuilderSubjectHasImage(normalizedRefs.subject)
      || (normalizedRefs.subjects || []).some(referenceBuilderSubjectHasImage)
    );
    if (!normalizedRefs.use_subject_reference && !rtvAutoUse) return [];
    if (segment?.no_character_present) {
      const imageBackedSubjects = normalizedRefs.subjects.filter(referenceBuilderSubjectHasImage);
      if (imageBackedSubjects.length) return [imageBackedSubjects[0]];
      if (referenceBuilderSubjectHasImage(normalizedRefs.subject)) {
        return [{
          ...normalizedRefs.subjects?.[0],
          description: normalizedRefs.subject?.description || normalizedRefs.subjects?.[0]?.description || "",
          image: normalizedRefs.subject?.image || {},
        }];
      }
      return [];
    }
    if (normalizedRefs.subject_count > 1 && segment) {
      const subjectIds = logicalSubjectIdsForScene(normalizedRefs, segment);
      const idSet = new Set(Array.isArray(subjectIds) ? subjectIds : [subjectIds].filter(Boolean));
      const mapped = normalizedRefs.subjects.filter((item) => idSet.has(item.id));
      if (mapped.length) return expandSubjectReferencesForRender(normalizedRefs, mapped);
      const imageBackedSubjects = logicalReferenceSubjects(normalizedRefs).filter(referenceBuilderSubjectHasImage);
      if (imageBackedSubjects.length === 1) return imageBackedSubjects;
      if (!imageBackedSubjects.length && referenceBuilderSubjectHasImage(normalizedRefs.subject)) {
        return [{
          ...normalizedRefs.subjects?.[0],
          description: normalizedRefs.subject?.description || normalizedRefs.subjects?.[0]?.description || "",
          image: normalizedRefs.subject?.image || {},
        }];
      }
      return [];
    }
    const subject = {
      ...normalizedRefs.subjects?.[0],
      description: normalizedRefs.subject?.description || normalizedRefs.subjects?.[0]?.description || "",
      image: normalizedRefs.subject?.image || normalizedRefs.subjects?.[0]?.image || {},
    };
    return referenceBuilderSubjectHasImage(subject) || String(subject.name || subject.description || "").trim() ? [subject] : [];
  }

  function miniMaxReferenceBuilderCatalog(refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder)) {
    const normalizedRefs = normalizeFluxReferenceBuilder(refs);
    const catalog = [];
    const add = (kind, item, fallbackLabel) => {
      const id = String(item?.id || "").trim();
      const image = item?.image && typeof item.image === "object" ? item.image : {};
      if (!id || (!String(image.path || "").trim() && !String(image.data || "").trim())) return;
      catalog.push({
        key: `${kind}:${id}`,
        kind,
        source_id: id,
        label: String(item?.name || item?.title || fallbackLabel || "Reference").trim() || "Reference",
        description: String(item?.description || "").trim(),
        reference_image_type: String(item?.reference_image_type || "single"),
        // The card type and who wears it, so clothing and props in the image pipeline are not taken for people.
        reference_type: String(item?.reference_type || ""),
        wears: String(item?.wears || ""),
        image,
      });
    };
    for (const subject of normalizedRefs.subjects || []) add("subject", subject, "Character reference");
    for (const extra of normalizedRefs.extra_subjects || []) {
      if (extra.send_to_minimax) add("extra", extra, "Extra character reference");
    }
    for (const location of normalizedRefs.locations || []) add("location", location, "Location reference");
    for (const sheet of normalizedRefs.ingredients_sheets || []) add("ingredients", sheet, "Ingredients sheet");
    return catalog;
  }

  function miniMaxMappedReferenceKeysForSegment(segment, refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder)) {
    if (!segment) return [];
    const normalizedRefs = normalizeFluxReferenceBuilder(refs);
    const catalogKeys = new Set(miniMaxReferenceBuilderCatalog(normalizedRefs).map((item) => item.key));
    const keys = [];
    const add = (key) => {
      const clean = String(key || "").trim();
      if (clean && catalogKeys.has(clean) && !keys.includes(clean)) keys.push(clean);
    };
    if (!segment.no_character_present) {
      for (const subject of referenceBuilderSubjectItemsForSegment(normalizedRefs, segment)) {
        add(`subject:${String(subject?.id || "").trim()}`);
      }
      for (const { extra } of logicalExtraSubjectsForScene(normalizedRefs, segment)) {
        if (extra.send_to_minimax && hasReferenceImage(extra.image || {})) add(`extra:${String(extra.id || "").trim()}`);
      }
    }
    const locationId = String(sceneReferenceMapValue(normalizedRefs.scene_map, segment) || "").trim();
    if (locationId) add(`location:${locationId}`);
    const sheetId = String(normalizedRefs.ingredients_scene_map?.[segment.id] || "").trim();
    if (sheetId) add(`ingredients:${sheetId}`);
    return keys;
  }

  function miniMaxForcedExtraReferenceKeysForSegment(segment, refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder)) {
    if (!segment || segment.no_character_present) return [];
    return logicalExtraSubjectsForScene(refs, segment)
      .filter(({ extra }) => extra.send_to_minimax && hasReferenceImage(extra.image || {}))
      .map(({ extra }) => `extra:${String(extra.id || "").trim()}`)
      .filter(Boolean);
  }

  function miniMaxDesiredReferenceKeysForSegment(segment, refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder)) {
    if (!segment) return [];
    const catalogKeys = new Set(miniMaxReferenceBuilderCatalog(refs).map((item) => item.key));
    const selected = Array.isArray(segment.minimax_h3_reference_keys)
      ? segment.minimax_h3_reference_keys
      : miniMaxMappedReferenceKeysForSegment(segment, refs);
    const forcedExtraKeys = new Set(miniMaxForcedExtraReferenceKeysForSegment(segment, refs));
    const seen = new Set();
    return [...selected, ...forcedExtraKeys]
      .map((key) => String(key || "").trim())
      .filter((key) => key && catalogKeys.has(key) && (!key.startsWith("extra:") || forcedExtraKeys.has(key)) && !seen.has(key) && seen.add(key));
  }

  function miniMaxReferenceKeysForSegment(segment, refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder)) {
    if (!segment) return [];
    return miniMaxDesiredReferenceKeysForSegment(segment, refs).slice(0, MAX_SCENE_REFERENCES);
  }

  function miniMaxReferenceBuilderImagePathsForSegment(segment, mode = miniMaxH3ModeForSegment(segment)) {
    return miniMaxOrderedImageReferenceItemsForSegment(segment, mode)
      .map((item) => String(item?.image?.path || "").trim())
      .filter(Boolean)
      .slice(0, 9);
  }

  function miniMaxPromptReferenceItemsForSegment(segment) {
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    const byKey = new Map(miniMaxReferenceBuilderCatalog(refs).map((item) => [item.key, item]));
    return miniMaxReferenceKeysForSegment(segment, refs)
      .map((key) => byKey.get(key))
      .filter(Boolean)
      .slice(0, MAX_SCENE_REFERENCES);
  }

  // The whole project switches pipeline at once, so the project setting decides.
  function isRefmodPipeline() {
    return normalizeProjectVideoEngine(state.projectVideoEngine) === "minimax_h3"
      && normalizeMiniMaxH3Pipeline(state.miniMaxH3Settings?.pipeline) === "refmod";
  }

  // The cards keep the token count their RefMod had when it was picked. Once per read of the library, bring them in line
  // with the RefMods on disk, so a RefMod saved again with fewer frames does not keep an old total and a false warning.
  let syncedLibrary = null;
  function syncRefmodCardsWithLibrary() {
    const request = loadRefmodLibrary();
    if (request === syncedLibrary) return;
    syncedLibrary = request;
    request.then((library) => {
      const refs = state.fluxReferenceBuilder || {};
      const cards = [refs.subjects, refs.locations, refs.extra_subjects].flatMap((list) => (Array.isArray(list) ? list : []));
      if (!syncRefmodCards(cards, library)) return;
      updateMiniMaxPromptCharacterStatus?.();
      syncMiniMaxReferenceButtons?.();
      autoSaveSessionQuiet?.("RefMod token counts");
    });
  }

  // The scene's RefMods in render order, labelled the way Text Encode with RefMods will number them. Items with
  // strength 0 are left out. Twin of refmod_items_for_scene in minimax/refmod_scene.py.
  function miniMaxRefmodItemsForSegment(segment) {
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    const subjectCards = sceneSubjectCards(segment, referenceBuilderSubjectItemsForSegment(refs, segment));
    const locationId = String(sceneReferenceMapValue(refs.scene_map, segment) || "").trim();
    const location = locationId ? (refs.locations || []).find((item) => String(item?.id || "") === locationId) || null : null;
    // A scene's clothing comes from its scene mapping and from each clothing card's "Worn by" link. The old per-scene
    // clothing choice (segment.refmod_clothing_override) no longer has a control, so it is not applied.
    // The scene's own "worn / used by" choice (Story Builder Scenes tab) replaces a card's "Worn by" link.
    // A pack card sends the parts the scene (or else the card) switched on.
    const composed = composeRefmodItems(subjectCards, [], location, refs.subjects || [], {}, segment?.scene_pack_parts);
    const items = applySceneItemUsers(composed, segment?.scene_item_users);
    // The scene audio is <Audio 1> in the render, so a pack's voice parts are numbered after it.
    const sceneAudio = miniMaxH3SettingsForSegment?.(segment)?.audio_mode !== "built_in_audio";
    return assignLabels(items.filter((item) => item.strength > 0), false, sceneAudio);
  }

  // The cards of a scene that use a RefPack, whether or not any of their parts are switched on.
  function miniMaxScenePackCards(segment) {
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    const subjectCards = sceneSubjectCards(segment, referenceBuilderSubjectItemsForSegment(refs, segment));
    const locationId = String(sceneReferenceMapValue(refs.scene_map, segment) || "").trim();
    const location = locationId ? (refs.locations || []).find((item) => String(item?.id || "") === locationId) : null;
    return [...subjectCards, location].filter((card) => card?.source === "refmod" && card.refmod?.pack);
  }

  // RefMod items in the shape the prompt writer expects for reference images. The "image path" is a marker
  // (refmod://name) so the existing ordering, de-duplication and signature code keeps working without a picture.
  // A pack's movement and voice are not pictures of anybody or anything, so the writer is not given them as subjects:
  // they are placed when the labels are attached. Both sort last, so the numbering of the others does not move.
  function miniMaxRefmodPromptItemsForSegment(segment) {
    return miniMaxRefmodItemsForSegment(segment).filter((item) => item.category !== "motion" && item.category !== "voice").map((item) => {
      const mod = item.pack ? `${item.mod_name}#${item.parts.join("+")}` : item.mod_name;
      return {
        key: item.key,
        kind: item.category === "background" ? "location" : item.category === "extra" ? "extra" : "subject",
        source_id: item.card_id,
        label: item.name,
        name: item.name,
        description: item.description,
        reference_image_type: item.count > 1 ? "multi_view" : "single",
        refmod: item,
        image: { path: `refmod://${mod}`, data: "", name: item.mod_name },
      };
    });
  }

  function miniMaxOrderedImageReferenceItemsForSegment(segment, mode = miniMaxH3ModeForSegment(segment)) {
    if (isRefmodPipeline()) return miniMaxRefmodPromptItemsForSegment(segment);
    const normalizedMode = normalizeMiniMaxH3Mode(mode);
    const ordered = [];
    if (normalizedMode === "image_reference_to_video" && segment?.minimax_h3_use_scene_image_as_start_frame) {
      const startFrame = segmentImageSource(segment);
      if (startFrame?.path || startFrame?.data) {
        const characterInfluence = miniMaxH3StartFrameCharacterInfluenceForSegment(segment);
        ordered.push({
          key: "scene:start_frame",
          kind: "start_frame",
          label: "Scene start frame",
          start_frame_character_influence: characterInfluence,
          description: characterInfluence === "face_hair_only"
            ? "Exact opening frame and authoritative source for pose, body proportions, wardrobe, accessories, composition, camera angle, environment, props, lighting, and every visible detail except face identity and hair."
            : "Exact opening frame, composition, pose, camera angle, environment, and lighting anchor.",
          image: {
            path: String(startFrame.path || "").trim(),
            data: String(startFrame.data || "").trim(),
            name: String(startFrame.name || "start_frame.png"),
          },
        });
      }
    }
    ordered.push(...miniMaxPromptReferenceItemsForSegment(segment));
    const seen = new Set();
    return ordered.filter((item) => {
      const path = String(item?.image?.path || "").trim();
      const data = String(item?.image?.data || "").trim();
      const fingerprint = path ? `path:${mediaPathKey(path)}` : data ? `data:${data}` : "";
      if (!fingerprint || seen.has(fingerprint)) return false;
      seen.add(fingerprint);
      return true;
    }).slice(0, 9);
  }

  function miniMaxReferencePurposeText(item, segment = null) {
    const faceHairOnly = Boolean(
      segment?.minimax_h3_use_scene_image_as_start_frame
      && miniMaxH3ModeForSegment(segment) === "image_reference_to_video"
      && miniMaxH3StartFrameCharacterInfluenceForSegment(segment) === "face_hair_only"
    );
    if (item?.kind === "start_frame") {
      return faceHairOnly
        ? "exact start frame and authority for every visible detail except face identity and hair"
        : "exact start frame, opening composition, pose, camera angle, environment, and lighting anchor";
    }
    if (item?.kind === "subject" && item?.reference_type === "outfit") return "clothing reference: garments, fabrics, colours, trims and accessories, worn by the character the prompt names";
    if (item?.refmod?.category === "clothing") return "clothing reference: garments, fabrics, colours, trims and accessories, worn by the character it follows";
    if (item?.refmod?.category === "object") return "object reference: shape, material, colour, markings and scale";
    if (item?.kind === "subject" && String(item?.refmod?.reference_type || item?.reference_type || "") === "creature") {
      return "creature identity reference: species, build, skin, fur or scales, colours and markings; it acts in the scene like a character";
    }
    if (item?.refmod?.category === "style") return "visual style reference: medium, palette, line quality, lighting and texture, applied to the whole scene";
    if (item?.kind === "subject") {
      if (faceHairOnly) return "face identity and hair reference only; do not copy clothing, body proportions, pose, accessories, framing, lighting, or background";
      const purpose = miniMaxH3ModeForSegment(segment) === "image_reference_to_video"
        ? "character identity, face, hair, complete outfit, footwear, accessories, and body-proportion reference"
        : "character identity, face, hair, clothing, and body-proportion reference";
      return purpose + (item?.reference_image_type === "multi_view"
        ? "; all panels depict the same character, not multiple people; use their complete appearance as framing reveals details outside the start-frame crop"
        : "");
    }
    if (item?.kind === "extra") {
      return item?.reference_image_type === "multi_view"
        ? "character reference sheet depicting the same non-speaking extra throughout; if it contains multiple panels, treat every panel as the same person, not separate people or scenes, and preserve one consistent identity, face, hair, clothing, accessories, and body proportions"
        : "character identity, face, hair, clothing, and body-proportion reference for this non-speaking extra";
    }
    if (item?.kind === "location") return "environment, location, architecture, layout, and atmosphere reference";
    if (item?.kind === "ingredients") {
      const searchable = `${item?.label || ""} ${item?.description || ""}`.toLowerCase();
      return /storyboard|story board|grid|panel/.test(searchable)
        ? "storyboard-grid reference whose panels are ordered visual beats"
        : "ordered ingredients, props, identity, or visual-detail reference";
    }
    return "visual reference";
  }

  function miniMaxH3MissingReferenceDescriptions(segment, mode = miniMaxH3ModeForSegment(segment)) {
    const missing = [];
    const normalizedMode = normalizeMiniMaxH3Mode(mode);
    if (!["reference_to_video", "image_reference_to_video", "video_to_video"].includes(normalizedMode)) return missing;
    // A RefMod is shown to the encoder as <Video n> or <Picture n> and is named by its card, so a missing description
    // only means the prompt has less to say about it. It never blocks prompt creation.
    if (isRefmodPipeline()) return missing;
    const items = (normalizedMode === "image_reference_to_video"
      ? miniMaxH3ImageReferencePromptItems(segment)
      : miniMaxOrderedImageReferenceItemsForSegment(segment, mode))
      .filter((item) => item?.kind === "subject" || item?.kind === "extra" || item?.kind === "location");
    items.forEach((item, index) => {
      const label = String(item?.label || `${item?.kind === "location" ? "Location" : "Character"} ${index + 1}`).trim();
      if (!String(item?.description || "").trim()) missing.push(`${label} (${item?.kind === "location" ? "location" : "character"})`);
    });
    return missing;
  }

  function miniMaxH3ReferenceCapacityStatus(segment, mode = miniMaxH3ModeForSegment(segment)) {
    const normalizedMode = normalizeMiniMaxH3Mode(mode);
    if (isRefmodPipeline()) {
      // A scene sends at most MAX_SCENE_REFERENCES RefMods. The token total only warns, it never blocks.
      syncRefmodCardsWithLibrary();
      const items = miniMaxRefmodItemsForSegment(segment);
      const allSubjects = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder).subjects || [];
      return {
        count: items.length, limit: MAX_SCENE_REFERENCES, referenceCount: items.length, noun: "RefMods",
        overflow: Math.max(0, items.length - MAX_SCENE_REFERENCES), labels: items.map((item) => item.name),
        tokenText: tokenStatusText(items), clothing: clothingChoices(items, allSubjects, undefined),
      };
    }
    if (!segment || !["reference_to_video", "image_reference_to_video", "video_to_video"].includes(normalizedMode)) return { count: 0, limit: MAX_SCENE_REFERENCES, overflow: 0, labels: [] };
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    if (normalizedMode === "image_reference_to_video") {
      const items = miniMaxH3ImageReferencePromptItems(segment, 99);
      // The start and end frames are not references. They share H3's nine images with them.
      const frames = items.filter((item) => item?.kind === "start_frame" || item?.kind === "end_frame").length;
      const referenceCount = miniMaxDesiredReferenceKeysForSegment(segment, refs).length;
      return {
        count: items.length,
        limit: Math.min(9, MAX_SCENE_REFERENCES + frames),
        referenceCount,
        noun: "reference images",
        overflow: Math.max(0, items.length - 9, referenceCount - MAX_SCENE_REFERENCES),
        labels: items.map((item, index) => String(item?.label || `Image ${index + 1}`)),
      };
    }
    const catalog = new Map(miniMaxReferenceBuilderCatalog(refs).map((item) => [item.key, item]));
    const seenImages = new Set();
    const imageFingerprint = (image = {}) => {
      const path = String(image?.path || "").trim();
      const data = String(image?.data || "").trim();
      return path ? `path:${mediaPathKey(path)}` : data ? `data:${data}` : "";
    };
    const desired = miniMaxDesiredReferenceKeysForSegment(segment, refs).map((key) => catalog.get(key)).filter((item) => {
      if (!item) return false;
      const fingerprint = imageFingerprint(item.image);
      if (!fingerprint || seenImages.has(fingerprint)) return false;
      seenImages.add(fingerprint);
      return true;
    });
    const labels = desired.map((item) => item.label);
    let count = desired.length;
    if (normalizedMode === "image_reference_to_video" && segment?.minimax_h3_use_scene_image_as_start_frame) {
      const startFrame = segmentImageSource(segment);
      if (startFrame?.path || startFrame?.data) {
        const fingerprint = imageFingerprint(startFrame);
        if (!fingerprint || !seenImages.has(fingerprint)) {
          if (fingerprint) seenImages.add(fingerprint);
          count += 1;
          labels.unshift("Scene start frame");
        }
      }
    }
    if (miniMaxH3ContinuityReferenceReserved(segment)) {
      count += 1;
      labels.push("Continuity frame");
    }
    const continuity = miniMaxH3ContinuityReferenceReserved(segment) ? 1 : 0;
    return {
      count, limit: Math.min(9, MAX_SCENE_REFERENCES + continuity), referenceCount: desired.length, noun: "reference images",
      overflow: Math.max(0, count - 9, desired.length - MAX_SCENE_REFERENCES), labels,
    };
  }

  function assertMiniMaxH3ReferenceCapacity(segment, mode = miniMaxH3ModeForSegment(segment)) {
    const status = miniMaxH3ReferenceCapacityStatus(segment, mode);
    if (!status.overflow) return status;
    if (status.referenceCount > MAX_SCENE_REFERENCES) {
      const extra = status.referenceCount - MAX_SCENE_REFERENCES;
      throw new Error(`This scene uses ${status.referenceCount} ${status.noun}, but a scene can use at most ${MAX_SCENE_REFERENCES}. Unmap or uncheck ${extra} of them.\n\nCurrent references:\n- ${status.labels.join("\n- ")}`);
    }
    throw new Error(`This scene requires ${status.count} MiniMax reference images, but H3 accepts at most 9 in this workflow. Uncheck or remove ${status.overflow} reference image${status.overflow === 1 ? "" : "s"}.\n\nCurrent references:\n- ${status.labels.join("\n- ")}`);
  }

  function assertMiniMaxH3ReferenceDescriptionsReady(segment, mode = miniMaxH3ModeForSegment(segment)) {
    assertMiniMaxH3ReferenceCapacity(segment, mode);
    const missing = miniMaxH3MissingReferenceDescriptions(segment, mode);
    if (!missing.length) return;
    if (isRefmodPipeline()) {
      throw new Error(`MiniMax prompt creation needs a description for every RefMod in the scene.\n\nMissing description for:\n- ${missing.join("\n- ")}\n\nOpen Reference Builder and type the description on that card (RefMods Studio can write one from the images).`);
    }
    throw new Error(
      `MiniMax prompt creation needs Reference Builder descriptions before it can assemble the fixed Image blocks.\n\nMissing description for:\n- ${missing.join("\n- ")}\n\nOpen Reference Builder and click Gemma Describe, or type the description manually, then create the prompt again.`,
    );
  }

  function openMiniMaxReferenceSelector() {
    if (normalizeProjectVideoEngine(state.projectVideoEngine) !== "minimax_h3") {
      toast("Set this project's Video Engine to MiniMax H3 before choosing MiniMax references.", true);
      return;
    }
    const segment = requireActiveSegment();
    if (!segment) return;
    // In the RefMod pipeline a scene's references come from its mapping. What is chosen here is what its RefPacks send.
    if (isRefmodPipeline()) {
      const packCards = miniMaxScenePackCards(segment);
      if (packCards.length) {
        openScenePackParts({
          segment, sceneName: sceneDisplayName(segment, segmentIndexInfo?.(segment)?.index), cards: packCards,
          sceneSeconds: () => Math.max(0, Number(segment.end || 0) - Number(segment.start || 0)),
          matchClip: (frames) => matchSceneToClip(segment, frames),
          limit: MAX_SCENE_REFERENCES, countNow: () => miniMaxRefmodItemsForSegment(segment).length,
          onChange: () => {
            updateMiniMaxPromptCharacterStatus?.();
            syncMiniMaxReferenceButtons?.();
            autoSaveSessionQuiet?.("RefPack parts");
          },
        });
        return;
      }
    }
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    const forcedExtraKeys = new Set(miniMaxForcedExtraReferenceKeysForSegment(segment, refs));
    const catalog = miniMaxReferenceBuilderCatalog(refs).filter((item) => item.kind !== "extra" || forcedExtraKeys.has(item.key));
    const startFrameReserved = miniMaxH3ModeForSegment(segment) === "image_reference_to_video"
      && Boolean(segment.minimax_h3_use_scene_image_as_start_frame)
      && Boolean(segmentImageSource(segment)?.path || segmentImageSource(segment)?.data);
    const promptInspiration = miniMaxH3ModeForSegment(segment) === "reference_to_video"
      && miniMaxH3SceneImageIsPromptInspiration(segment);
    const continuityReserved = miniMaxH3ContinuityReferenceReserved(segment);
    const maxLibraryReferences = Math.max(0, Math.min(MAX_SCENE_REFERENCES, 9 - (startFrameReserved ? 1 : 0) - (continuityReserved ? 1 : 0)));
    let selectedKeys = miniMaxReferenceKeysForSegment(segment, refs).slice(0, maxLibraryReferences);
    let useAutomaticMappings = !Array.isArray(segment.minimax_h3_reference_keys);

    const backdrop = document.createElement("div");
    backdrop.style.cssText = "position:fixed;inset:0;z-index:100020;background:rgba(0,0,0,.72);display:flex;align-items:center;justify-content:center;padding:22px;box-sizing:border-box;";
    const box = document.createElement("div");
    box.style.cssText = "width:min(1100px,calc(100vw - 44px));max-height:calc(100vh - 48px);overflow:hidden;border:1px solid #155e75;border-radius:8px;background:#0b1220;color:#f8fafc;display:flex;flex-direction:column;";
    const header = document.createElement("div");
    header.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:10px;padding:13px 15px;border-bottom:1px solid #155e75;background:#083344;";
    const heading = document.createElement("div");
    heading.textContent = `${sceneDisplayName(segment, segmentIndexInfo(segment).index)} — MiniMax H3 References`;
    heading.style.cssText = "font-size:16px;font-weight:900;color:#cffafe;";
    const close = makeButton("Cancel");
    header.append(heading, close);
    const note = document.createElement("div");
    note.textContent = startFrameReserved
      ? `The scene image is reserved as Image 1 and the exact start frame. Choose up to ${maxLibraryReferences} additional Reference Builder image${maxLibraryReferences === 1 ? "" : "s"}.${continuityReserved ? " One final slot is reserved for the previous rendered scene's continuity frame." : ""}`
      : `Choose up to ${maxLibraryReferences} existing Reference Builder image${maxLibraryReferences === 1 ? "" : "s"}. The numbered order is sent into MiniMax H3 exactly as shown.${promptInspiration ? " The scene image is prompt-only LLM inspiration and does not consume a MiniMax reference slot." : ""}${continuityReserved ? " One final slot is reserved for the previous rendered scene's continuity frame." : ""} Scene character/location mappings are used automatically until you save a custom selection.`;
    note.style.cssText = "font-size:12px;color:#cbd5e1;line-height:1.45;padding:11px 15px;border-bottom:1px solid #1e293b;";
    const body = document.createElement("div");
    body.style.cssText = "display:grid;grid-template-columns:minmax(0,1.25fr) minmax(320px,.75fr);gap:12px;padding:12px;overflow:auto;min-height:260px;";
    const availablePanel = document.createElement("div");
    const selectedPanel = document.createElement("div");
    for (const panel of [availablePanel, selectedPanel]) panel.style.cssText = "border:1px solid #334155;border-radius:7px;background:#111827;padding:10px;display:flex;flex-direction:column;gap:9px;min-width:0;";
    const availableTitle = document.createElement("div");
    availableTitle.textContent = "Reference Builder Images";
    availableTitle.style.cssText = "font-size:13px;font-weight:900;color:#a5f3fc;";
    const selectedTitle = document.createElement("div");
    selectedTitle.style.cssText = availableTitle.style.cssText;
    const availableList = document.createElement("div");
    availableList.style.cssText = "display:grid;grid-template-columns:repeat(auto-fill,minmax(145px,1fr));gap:8px;";
    const selectedList = document.createElement("div");
    selectedList.style.cssText = "display:flex;flex-direction:column;gap:7px;";
    availablePanel.append(availableTitle, availableList);
    selectedPanel.append(selectedTitle, selectedList);
    body.append(availablePanel, selectedPanel);

    const referenceThumb = (item) => {
      const wrap = document.createElement("div");
      wrap.style.cssText = "height:92px;border:1px solid #334155;border-radius:6px;background:#020617;overflow:hidden;display:flex;align-items:center;justify-content:center;";
      const img = document.createElement("img");
      img.alt = item.label || "Reference";
      img.src = String(item.image?.data || "").trim() || makeEditorImageUrl(item.image?.path || "");
      img.style.cssText = "width:100%;height:100%;object-fit:cover;";
      wrap.append(img);
      return wrap;
    };
    const kindLabel = (kind) => ({ subject: "Character", extra: "Mapped Extra", location: "Location", ingredients: "Ingredients" }[kind] || "Reference");
    const renderLists = () => {
      selectedKeys = selectedKeys.filter((key, index, list) => catalog.some((item) => item.key === key) && list.indexOf(key) === index).slice(0, maxLibraryReferences);
      selectedTitle.textContent = `Selected Order (${selectedKeys.length}/${maxLibraryReferences})${startFrameReserved ? " — follows Image 1 start frame" : ""}${useAutomaticMappings ? " — Automatic Scene Mappings" : ""}`;
      availableList.replaceChildren();
      selectedList.replaceChildren();
      if (!catalog.length) {
        const empty = document.createElement("div");
        empty.textContent = "No saved character, location, or ingredients-sheet images are available. Open Reference Builder and add images first.";
        empty.style.cssText = "grid-column:1/-1;border:1px dashed #475569;border-radius:6px;color:#94a3b8;padding:18px;line-height:1.45;";
        availableList.append(empty);
      }
      for (const item of catalog) {
        const chosen = selectedKeys.includes(item.key);
        const card = document.createElement("div");
        card.style.cssText = `border:2px solid ${chosen ? "#0891b2" : "#334155"};border-radius:7px;background:${chosen ? "#083344" : "#0f172a"};padding:7px;display:flex;flex-direction:column;gap:6px;min-width:0;`;
        card.append(referenceThumb(item));
        const label = document.createElement("div");
        label.textContent = item.label;
        label.title = item.description || item.label;
        label.style.cssText = "font-size:11px;font-weight:900;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
        const type = document.createElement("div");
        type.textContent = kindLabel(item.kind);
        type.style.cssText = "font-size:10px;color:#94a3b8;text-transform:uppercase;";
        const add = makeButton(chosen ? "Selected" : "Add");
        add.disabled = chosen || selectedKeys.length >= maxLibraryReferences;
        add.onclick = () => { useAutomaticMappings = false; selectedKeys.push(item.key); renderLists(); };
        card.append(label, type, add);
        availableList.append(card);
      }
      selectedKeys.forEach((key, index) => {
        const item = catalog.find((entry) => entry.key === key);
        if (!item) return;
        const row = document.createElement("div");
        row.style.cssText = "display:grid;grid-template-columns:34px 52px minmax(0,1fr) auto;gap:7px;align-items:center;border:1px solid #334155;border-radius:6px;background:#0f172a;padding:6px;";
        const number = document.createElement("div");
        number.textContent = String(index + 1 + (startFrameReserved ? 1 : 0));
        number.style.cssText = "font-size:18px;font-weight:900;text-align:center;color:#67e8f9;";
        const thumb = referenceThumb(item);
        thumb.style.height = "46px";
        const label = document.createElement("div");
        label.innerHTML = `<div style="font-size:11px;font-weight:900;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(item.label)}</div><div style="font-size:9px;color:#94a3b8;text-transform:uppercase;margin-top:3px;">${escapeHtml(kindLabel(item.kind))}</div>`;
        const controls = document.createElement("div");
        controls.style.cssText = "display:flex;gap:4px;";
        const up = makeButton("↑");
        const down = makeButton("↓");
        const remove = makeButton("×");
        up.disabled = index === 0;
        down.disabled = index === selectedKeys.length - 1;
        up.onclick = () => { useAutomaticMappings = false; [selectedKeys[index - 1], selectedKeys[index]] = [selectedKeys[index], selectedKeys[index - 1]]; renderLists(); };
        down.onclick = () => { useAutomaticMappings = false; [selectedKeys[index + 1], selectedKeys[index]] = [selectedKeys[index], selectedKeys[index + 1]]; renderLists(); };
        remove.onclick = () => { useAutomaticMappings = false; selectedKeys.splice(index, 1); renderLists(); };
        controls.append(up, down, remove);
        row.append(number, thumb, label, controls);
        selectedList.append(row);
      });
      if (!selectedKeys.length) {
        const empty = document.createElement("div");
        empty.textContent = startFrameReserved
          ? "The scene start frame remains Image 1. No additional character, location, or storyboard references are selected."
          : "No Reference Builder images selected.";
        empty.style.cssText = "border:1px dashed #475569;border-radius:6px;color:#94a3b8;padding:14px;line-height:1.4;";
        selectedList.append(empty);
      }
    };

    const footer = document.createElement("div");
    footer.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:11px 15px;border-top:1px solid #1e293b;";
    const utility = document.createElement("div");
    utility.style.cssText = "display:flex;gap:7px;flex-wrap:wrap;";
    const mappedDefaults = makeButton("Use Scene Mappings");
    const clearSelection = makeButton("Clear Selection");
    const openBuilder = makeButton("Open Reference Builder");
    mappedDefaults.onclick = () => { useAutomaticMappings = true; selectedKeys = miniMaxMappedReferenceKeysForSegment(segment, refs); renderLists(); };
    clearSelection.onclick = () => { useAutomaticMappings = false; selectedKeys = []; renderLists(); };
    openBuilder.onclick = () => { backdrop.remove(); openReferenceBuilderTargetChooser(); };
    utility.append(mappedDefaults, clearSelection, openBuilder);
    const save = makeButton("Save MiniMax Reference Order", "primary");
    save.onclick = async () => {
      pushHistory();
      segment.minimax_h3_reference_keys = useAutomaticMappings ? null : selectedKeys.slice(0, maxLibraryReferences);
      backdrop.remove();
      syncMiniMaxReferenceButtons();
      await autoSaveSessionQuiet("MiniMax H3 scene references");
      const savedCount = miniMaxReferenceKeysForSegment(segment).slice(0, maxLibraryReferences).length;
      const totalCount = savedCount + (startFrameReserved ? 1 : 0) + (continuityReserved ? 1 : 0);
      toast(useAutomaticMappings
        ? `MiniMax H3 will automatically follow this scene's Reference Builder mappings (${totalCount}/9 images${startFrameReserved ? ", including the start frame" : ""}${continuityReserved ? ", including the reserved continuity frame" : ""}).`
        : `Saved ${totalCount} ordered MiniMax H3 image${totalCount === 1 ? "" : "s"}${startFrameReserved ? " including Image 1 as the exact start frame" : ""}${continuityReserved ? " including the reserved continuity frame" : ""}.`);
    };
    footer.append(utility, save);
    box.append(header, note, body, footer);
    backdrop.append(box);
    document.body.append(backdrop);
    close.onclick = () => backdrop.remove();
    backdrop.addEventListener("pointerdown", (event) => { if (event.target === backdrop) backdrop.remove(); });
    renderLists();
  }

  function rtvReferencesForSegment(segment = activeSegment()) {
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    const references = { subjects: [], background: {}, use_subject_placeholder: false };
    const referenceBehavior = rtvReferenceBehaviorForSegment(segment);
    references.reference_behavior = referenceBehavior;
    if (referenceBehavior === "first_last_frame") {
      const firstFrame = segmentImageSource(segment);
      const lastFrame = firstLastFrameResolvedEndImageSource(segment);
      if (firstFrame?.path || firstFrame?.data) {
        references.subjects.push({
          ...rtvReferenceImagePayload(firstFrame),
          label: "First frame",
          reference_type: "first_frame",
          first_last_frame_role: "first",
        });
      }
      if (lastFrame?.path || lastFrame?.data) {
        references.subjects.push({
          ...rtvReferenceImagePayload(lastFrame),
          label: "Last frame",
          reference_type: "last_frame",
          first_last_frame_role: "last",
        });
      }
      return references;
    }
    const addSubject = (item) => {
      const image = item?.image || {};
      if (!image.path && !image.data) return;
      references.subjects.push({
        ...rtvReferenceImagePayload(image),
        label: [item?.reference_type, item?.name || item?.description || ""].map((value) => String(value || "").trim()).filter(Boolean).join(": "),
        reference_type: String(item?.reference_type || "character"),
      });
    };
    referenceBuilderSubjectItemsForSegment(refs, segment).forEach(addSubject);
    const sceneImageAnchor = rtvSceneImageAnchorPayload(segment);
    references.subjects = references.subjects.slice(0, sceneImageAnchor ? 3 : 4);
    if (sceneImageAnchor) references.subjects.push(sceneImageAnchor);
    if (segment?.no_character_present && !references.subjects.length) {
      references.use_subject_placeholder = true;
      references.subjects.push({
        path: "",
        data: "",
        name: "",
        label: "Neutral placeholder used for MSR subject slot",
        reference_type: "placeholder",
        placeholder: true,
      });
    }
    if (refs.use_location_references && segment) {
      const locId = String(sceneReferenceMapValue(refs.scene_map, segment) || "");
      const location = refs.locations.find((item) => item.id === locId);
      const image = location?.image || {};
      if (image.path || image.data) {
        references.background = {
          ...rtvReferenceImagePayload(image),
          label: String(location?.name || location?.description || ""),
        };
      }
    }
    return references;
  }

  function nbReferenceContextForSegment(segment = activeSegment()) {
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    const context = fluxReferenceContextForSegment(segment);
    if (!refs.use_subject_reference) {
      context.has_subject_reference = false;
      context.subject_reference_count = 0;
      context.subject_description = "";
    }
    if (!refs.use_location_references) {
      context.has_location_reference = false;
      context.location_name = "";
      context.location_description = "";
    }
    return context;
  }

  function fluxReferenceContextForSegment(segment = activeSegment()) {
    const refs = normalizeFluxReferenceBuilder(state.fluxReferenceBuilder);
    const context = {
      has_subject_reference: false,
      has_location_reference: false,
      subject_reference_count: 0,
      subject_description: "",
      location_name: "",
      location_description: "",
    };
    if (!segment?.no_character_present) {
      const mappedSubjects = referenceBuilderSubjectItemsForSegment(refs, segment);
      const described = mappedSubjects
        .filter((item) => item?.description || item?.name)
        .map((item, index) => {
          const type = String(item.reference_type || "character").trim();
          const label = item.name || `Reference ${index + 1}`;
          return `${type}: ${label}: ${item.description || ""}`.trim();
        });
      const hasImage = mappedSubjects.some((item) => item?.image?.path || item?.image?.data);
      if (hasImage || described.length) {
        context.has_subject_reference = hasImage;
        context.subject_reference_count = mappedSubjects.filter((item) => item?.image?.path || item?.image?.data).length || mappedSubjects.length;
        context.subject_description = described.join("\n");
      }
    }
    if (refs.use_location_references && segment) {
      const locId = String(sceneReferenceMapValue(refs.scene_map, segment) || "");
      const location = refs.locations.find((item) => item.id === locId);
      const image = location?.image || {};
      if (location && (image.path || image.data || location.name || location.description)) {
        context.has_location_reference = Boolean(image.path || image.data);
        context.location_name = location.name || "";
        context.location_description = location.description || "";
      }
    }
    return context;
  }

  return {
    assertMiniMaxH3ReferenceCapacity, assertMiniMaxH3ReferenceDescriptionsReady, isRefmodPipeline, miniMaxRefmodItemsForSegment,
    fluxReferenceContextForSegment, miniMaxDesiredReferenceKeysForSegment, miniMaxH3ReferenceCapacityStatus,
    miniMaxOrderedImageReferenceItemsForSegment, miniMaxReferenceBuilderImagePathsForSegment,
    miniMaxReferenceKeysForSegment, miniMaxReferencePurposeText, nbReferenceContextForSegment,
    openMiniMaxReferenceSelector, referenceBuilderSubjectItemsForSegment, rtvReferencesForSegment,
  };
}
