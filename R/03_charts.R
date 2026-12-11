
# ==============================================================
#  STEP 2 (Member 2): Charts to understand the data (EDA)
# --------------------------------------------------------------
#  Input : data/hybrid/hybrid_dataset.csv, data/processed/cleaned_*.csv
#  Output: 6 PNG charts in app/static/img/plots/ (also used on the website)
#
#  How to run: open Insta_AI.Rproj in RStudio, open this file, click "Source"
#          or: Rscript R/03_charts.R
# ==============================================================

library(dplyr)
library(tidyr)      # pivot_longer() to reshape data for charts
library(ggplot2)

out <- "app/static/img/plots/"
dir.create(out, recursive = TRUE, showWarnings = FALSE)

# One fixed colour per class, used in every chart (colour-blind safe)
class_colors <- c(Normal = "#2a78d6", Suspicious = "#eb6834", Fake = "#1baf7a")
dataset_names <- c(d1_kaggle = "D1 Kaggle",
                   d2_instafake_fake = "D2 InstaFake fake",
                   d3_instafake_automated = "D3 InstaFake bots")

hybrid <- read.csv("data/hybrid/hybrid_dataset.csv")
hybrid$class   <- factor(hybrid$label, levels = 0:2, labels = c("Normal", "Suspicious", "Fake"))
hybrid$dataset <- dataset_names[hybrid$source]

theme_set(theme_minimal(base_size = 12) +
          theme(plot.title = element_text(face = "bold"), panel.grid.minor = element_blank()))


# --------------------------------------------------------------
#  Chart 1: How many accounts in each class
# --------------------------------------------------------------
counts <- hybrid %>% count(class) %>% mutate(text = paste0(n, " (", round(100 * n / sum(n)), "%)"))

ggplot(counts, aes(x = class, y = n, fill = class)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = text), vjust = -0.4) +
  scale_fill_manual(values = class_colors) +
  labs(title = "Hybrid dataset: 3,250 accounts, uneven classes", x = NULL, y = "Accounts") +
  theme(legend.position = "none")
ggsave(paste0(out, "class_balance.png"), width = 6, height = 4, dpi = 140, bg = "white")


# --------------------------------------------------------------
#  Chart 2: Which classes come from which original dataset
# --------------------------------------------------------------
ggplot(hybrid, aes(x = dataset, fill = class)) +
  geom_bar(position = position_dodge(preserve = "single"), width = 0.75) +
  geom_text(stat = "count", aes(label = after_stat(count)),
            position = position_dodge(width = 0.75), vjust = -0.4, size = 3.5) +
  scale_fill_manual(values = class_colors) +
  labs(title = "Accounts per class in each original dataset", x = NULL, y = "Accounts", fill = NULL) +
  theme(legend.position = "top")
ggsave(paste0(out, "class_counts_by_source.png"), width = 8, height = 4.5, dpi = 140, bg = "white")


# --------------------------------------------------------------
#  Chart 3: Which columns each dataset had BEFORE merging
# --------------------------------------------------------------
cleaned <- bind_rows(read.csv("data/processed/cleaned_d1.csv"),
                     read.csv("data/processed/cleaned_d2.csv"),
                     read.csv("data/processed/cleaned_d3.csv"))
feature_cols <- names(cleaned)[1:12]

available <- cleaned %>%
  group_by(source) %>%
  summarise(across(all_of(feature_cols), ~ ifelse(all(is.na(.x)), "missing", "has it"))) %>%
  pivot_longer(-source, names_to = "column", values_to = "status") %>%
  mutate(dataset = dataset_names[source], column = factor(column, levels = feature_cols))

ggplot(available, aes(x = column, y = dataset, fill = status)) +
  geom_tile(color = "white", linewidth = 1) +
  scale_fill_manual(values = c("has it" = "#2a78d6", "missing" = "#cde2fb")) +
  labs(title = "Which columns each dataset has before merging", x = NULL, y = NULL, fill = NULL) +
  theme(axis.text.x = element_text(angle = 40, hjust = 1), legend.position = "top")
ggsave(paste0(out, "column_availability.png"), width = 10, height = 3.8, dpi = 140, bg = "white")


# --------------------------------------------------------------
#  Chart 4: How the 3 classes differ (box plots)
# --------------------------------------------------------------
long <- hybrid %>%
  transmute(class,
            `log(1 + followers)` = log_followers,
            `log(1 + following)` = log_following,
            `log(1 + posts)`     = log_posts,
            `Bio length`         = bio_length,
            `Digits in username (ratio)` = username_digit_ratio) %>%
  pivot_longer(-class, names_to = "feature", values_to = "value")

ggplot(long, aes(x = class, y = value, fill = class)) +
  geom_boxplot(outlier.shape = NA, width = 0.6) +
  facet_wrap(~ feature, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = class_colors) +
  labs(title = "How Normal, Suspicious and Fake accounts differ", x = NULL, y = NULL) +
  theme(legend.position = "none")
ggsave(paste0(out, "feature_distributions.png"), width = 11, height = 6.5, dpi = 140, bg = "white")


# --------------------------------------------------------------
#  Chart 5: Followers vs following (one panel per class)
# --------------------------------------------------------------
ggplot(hybrid, aes(x = following + 1, y = followers + 1, color = class)) +
  geom_point(data = select(hybrid, -class), color = "grey85", size = 0.8) +   # all accounts in grey
  geom_point(size = 1, alpha = 0.6) +
  facet_wrap(~ class) +
  scale_x_log10() + scale_y_log10() +
  scale_color_manual(values = class_colors) +
  labs(title = "Followers vs following (grey = all accounts)",
       x = "Following + 1 (log scale)", y = "Followers + 1 (log scale)") +
  theme(legend.position = "none")
ggsave(paste0(out, "followers_vs_following.png"), width = 11, height = 4, dpi = 140, bg = "white")


# --------------------------------------------------------------
#  Chart 6: Correlation between the features
# --------------------------------------------------------------
model_features <- names(hybrid)[1:17]
corr <- as.data.frame(as.table(cor(hybrid[model_features])))
names(corr) <- c("x", "y", "r")

ggplot(corr, aes(x = x, y = y, fill = r)) +
  geom_tile() +
  geom_text(aes(label = sprintf("%.2f", r)), size = 2.4) +
  scale_fill_gradient2(low = "#2a78d6", mid = "#f0efec", high = "#e34948", limits = c(-1, 1)) +
  labs(title = "Correlation between features (blue = negative, red = positive)", x = NULL, y = NULL) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
ggsave(paste0(out, "correlation_heatmap.png"), width = 10, height = 8.5, dpi = 140, bg = "white")


# --------------------------------------------------------------
#  Table: the typical (median) account in each class
# --------------------------------------------------------------
cat("\nMedian account per class:\n")
print(hybrid %>% group_by(class) %>%
        summarise(followers = median(followers), following = median(following),
                  posts = median(posts), bio_length = median(bio_length),
                  digits_in_username = median(username_digit_ratio),
                  profile_pic = median(has_profile_pic)))
cat("\nSaved 6 charts in", out, "\n")
