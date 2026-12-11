# ==============================================================
#  STEP 2 (Member 2): Merge the 3 datasets into one HYBRID dataset
#                     and clean it again
# --------------------------------------------------------------
#  Input : data/processed/cleaned_d1.csv, cleaned_d2.csv, cleaned_d3.csv
#  Output: data/hybrid/hybrid_dataset.csv
#          models/feature_caps.json   (the website uses the same caps)
#
#  How to run: open Insta_AI.Rproj in RStudio, open this file, click "Source"
#          or: Rscript R/02_build_hybrid.R
# ==============================================================

library(dplyr)
library(VIM)        # kNN() fills empty values from the most similar accounts
library(jsonlite)   # to save the caps as a .json file

feature_cols <- c("has_profile_pic", "username_length", "username_digit_ratio",
                  "fullname_words", "fullname_digit_ratio", "name_equals_username",
                  "bio_length", "has_external_url", "is_private",
                  "posts", "followers", "following")


# --------------------------------------------------------------
#  1. Combine the 3 cleaned datasets
# --------------------------------------------------------------
hybrid <- bind_rows(read.csv("data/processed/cleaned_d1.csv"),
                    read.csv("data/processed/cleaned_d2.csv"),
                    read.csv("data/processed/cleaned_d3.csv"))
cat("Combined rows:", nrow(hybrid), "\n")


# --------------------------------------------------------------
#  2. Remove duplicates ACROSS the datasets
# --------------------------------------------------------------
rows_before <- nrow(hybrid)
hybrid <- hybrid %>% distinct(across(all_of(c(feature_cols, "label"))), .keep_all = TRUE)

# Same profile numbers but different labels -> we cannot trust them, remove
hybrid <- hybrid %>%
  group_by(across(all_of(feature_cols))) %>%
  filter(n_distinct(label) == 1) %>%
  ungroup()
cat("Removed duplicates / conflicts:", rows_before - nrow(hybrid), "\n")


# --------------------------------------------------------------
#  3. Fill values we KNOW are true
#     D3 has the posts of every account. Instagram only shows posts
#     of PUBLIC accounts, so every D3 account is public.
# --------------------------------------------------------------
hybrid$is_private[hybrid$source == "d3_instafake_automated"] <- 0


# --------------------------------------------------------------
#  4. Fill the other empty values with kNN
#     Each empty value is copied from the 5 most similar accounts.
#     We compare accounts ONLY by their profile numbers,
#     NEVER by label or source (so the answer cannot leak in).
#     We use log() of the big counts so huge accounts don't dominate.
# --------------------------------------------------------------
cat("\nEmpty values before filling:\n")
print(colSums(is.na(hybrid[feature_cols])))

hybrid$log_followers <- round(log1p(hybrid$followers), 4)
hybrid$log_following <- round(log1p(hybrid$following), 4)
hybrid$log_posts     <- round(log1p(hybrid$posts), 4)

compare_by <- c("has_profile_pic", "username_length", "username_digit_ratio",
                "fullname_words", "fullname_digit_ratio", "name_equals_username",
                "bio_length", "has_external_url", "is_private",
                "log_followers", "log_following", "log_posts")
empty_cols <- feature_cols[colSums(is.na(hybrid[feature_cols])) > 0]

hybrid <- kNN(as.data.frame(hybrid), variable = empty_cols, dist_var = compare_by,
              k = 5, imp_var = FALSE)


# --------------------------------------------------------------
#  5. Fix the types again
# --------------------------------------------------------------
for (col in c("has_profile_pic", "name_equals_username", "has_external_url", "is_private")) {
  hybrid[[col]] <- ifelse(hybrid[[col]] >= 0.5, 1, 0)          # must be 0 or 1
}
for (col in c("username_digit_ratio", "fullname_digit_ratio")) {
  hybrid[[col]] <- round(pmin(pmax(hybrid[[col]], 0), 1), 2)   # between 0 and 1
}
for (col in c("username_length", "fullname_words", "bio_length")) {
  hybrid[[col]] <- round(hybrid[[col]])                         # whole numbers
}


# --------------------------------------------------------------
#  6. Cap very large counts at the 99.5th percentile
#     (a few celebrity-size accounts would distort the model)
# --------------------------------------------------------------
caps <- list(
  posts     = ceiling(quantile(hybrid$posts,     0.995, names = FALSE)),
  followers = ceiling(quantile(hybrid$followers, 0.995, names = FALSE)),
  following = ceiling(quantile(hybrid$following, 0.995, names = FALSE))
)
hybrid$posts     <- pmin(hybrid$posts,     caps$posts)
hybrid$followers <- pmin(hybrid$followers, caps$followers)
hybrid$following <- pmin(hybrid$following, caps$following)

dir.create("models", showWarnings = FALSE)
write_json(caps, "models/feature_caps.json", auto_unbox = TRUE, pretty = TRUE)
cat("\nCaps:", unlist(caps), "\n")


# --------------------------------------------------------------
#  7. Add new features
# --------------------------------------------------------------
hybrid <- hybrid %>% mutate(
  follower_following_ratio = round(followers / (following + 1), 4),
  posts_per_follower       = round(posts / (followers + 1), 4),
  log_followers            = round(log1p(followers), 4),   # again, after capping
  log_following            = round(log1p(following), 4),
  log_posts                = round(log1p(posts), 4)
)


# --------------------------------------------------------------
#  8. Final checks and save
# --------------------------------------------------------------
final_cols <- c(feature_cols,
                "follower_following_ratio", "posts_per_follower",
                "log_followers", "log_following", "log_posts",
                "source", "original_label", "label")
hybrid <- hybrid[, final_cols]

stopifnot(sum(is.na(hybrid)) == 0)              # no empty values left
stopifnot(all(hybrid$label %in% c(0, 1, 2)))    # only our 3 labels

dir.create("data/hybrid", showWarnings = FALSE)
write.csv(hybrid, "data/hybrid/hybrid_dataset.csv", row.names = FALSE)

cat("\nFinal rows:", nrow(hybrid), "\n")
print(table(class = factor(hybrid$label, levels = 0:2,
                           labels = c("Normal", "Suspicious", "Fake"))))
cat("Saved data/hybrid/hybrid_dataset.csv and models/feature_caps.json\n")
