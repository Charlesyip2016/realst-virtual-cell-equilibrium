suppressPackageStartupMessages(library(CellChat))

base_dir <- normalizePath("outputs/targeted_breast_communication", mustWork = TRUE)
out_dir <- file.path(base_dir, "cellchat")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
sections <- c("breast_A1", "breast_A2")
pathways <- c("TGFb", "VEGF", "CXCL")
focus <- data.frame(
  source = c("support", "suppress", "support"),
  target = c("attack", "attack", "proliferate"),
  pathway_name = c("TGFb", "TGFb", "VEGF")
)

all_rows <- list()
for (section in sections) {
  counts <- read.csv(gzfile(file.path(base_dir, paste0(section, "_targeted_counts.csv.gz"))), row.names = 1, check.names = FALSE)
  strategies <- read.csv(file.path(base_dir, paste0(section, "_strategies.csv")), check.names = FALSE)
  shared <- intersect(colnames(counts), strategies$spot_id)
  counts <- as.matrix(counts[, shared, drop = FALSE])
  storage.mode(counts) <- "numeric"
  meta <- data.frame(labels = factor(strategies$strategy[match(shared, strategies$spot_id)]), row.names = shared)

  cellchat <- createCellChat(object = counts, meta = meta, group.by = "labels")
  database <- CellChatDB.human
  database$interaction <- subset(database$interaction, pathway_name %in% pathways)
  cellchat@DB <- database
  cellchat <- subsetData(cellchat)
  cellchat <- identifyOverExpressedGenes(cellchat)
  cellchat <- identifyOverExpressedInteractions(cellchat)
  cellchat <- computeCommunProb(cellchat, raw.use = TRUE, population.size = FALSE, nboot = 100, seed.use = 20260717)
  cellchat <- computeCommunProbPathway(cellchat)
  cellchat <- aggregateNet(cellchat)
  result <- subsetCommunication(cellchat, thresh = 0.05)
  if (is.null(result) || nrow(result) == 0) {
    result <- data.frame(source = character(), target = character(), ligand = character(), receptor = character(), prob = numeric(), pval = numeric(), pathway_name = character())
  }
  result$section <- section
  write.csv(result, file.path(out_dir, paste0(section, "_cellchat_targeted_interactions.csv")), row.names = FALSE)
  focus_rows <- merge(focus, result, by = c("source", "target", "pathway_name"), all.x = TRUE)
  focus_rows$prob[is.na(focus_rows$prob)] <- 0
  focus_rows$pval[is.na(focus_rows$pval)] <- 1
  aggregate_prob <- aggregate(prob ~ source + target + pathway_name, data = focus_rows, FUN = sum)
  aggregate_pval <- aggregate(pval ~ source + target + pathway_name, data = focus_rows, FUN = min)
  aggregate_focus <- merge(aggregate_prob, aggregate_pval, by = c("source", "target", "pathway_name"))
  aggregate_focus$section <- section
  all_rows[[section]] <- aggregate_focus
}

summary <- do.call(rbind, all_rows)
write.csv(summary, file.path(out_dir, "cellchat_locked_axis_summary.csv"), row.names = FALSE)
