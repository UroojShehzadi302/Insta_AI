# ==============================================================
#  STEP 1 (Member 1): Clean each original dataset
# --------------------------------------------------------------
#  Input : data/raw/        (3 original datasets, never edited)
#  Output: data/processed/cleaned_d1.csv, cleaned_d2.csv, cleaned_d3.csv
#
#  How to run: open Insta_AI.Rproj in RStudio, open this file, click "Source"
#          or: Rscript R/01_clean_datasets.R   (from the Insta_AI folder)
# ==============================================================

library(dplyr)      # for filter(), distinct(), bind_rows()
library(jsonlite)   # to read the InstaFake .json files

# Our 3 labels:  0 = Normal,  1 = Suspicious,  2 = Fake


# --------------------------------------------------------------
#  D1: Kaggle "Instagram fake spammer genuine accounts"
# --------------------------------------------------------------
train <- read.csv("data/raw/kaggle_fake_spammer/train.csv", check.names = FALSE)
test  <- read.csv("data/raw/kaggle_fake_spammer/test.csv",  check.names = FALSE)
d1_raw <- rbind(train, test)                     # 576 + 120 = 696 rows

# Rename the columns to our shared names
d1 <- data.frame(
  has_profile_pic      = d1_raw$`profile pic`,
  username_length      = NA,                     # D1 does not have this column
  username_digit_ratio = d1_raw$`nums/length username`,
  fullname_words       = d1_raw$`fullname words`,
  fullname_digit_ratio = d1_raw$`nums/length fullname`,
  name_equals_username = d1_raw$`name==username`,
  bio_length           = d1_raw$`description length`,
  has_external_url     = d1_raw$`external URL`,
  is_private           = d1_raw$private,
  posts                = d1_raw$`#posts`,
  followers            = d1_raw$`#followers`,
  following            = d1_raw$`#follows`,
  source               = "d1_kaggle",
  original_label       = ifelse(d1_raw$fake == 1, "fake_or_spammer", "genuine"),
  label                = ifelse(d1_raw$fake == 1, 2, 0)        # fake -> 2 (Fake)
)


# --------------------------------------------------------------
#  D2: InstaFake "fake" dataset (fake vs real accounts)
# --------------------------------------------------------------
d2_raw <- rbind(fromJSON("data/raw/instafake/fakeAccountData.json"),
                fromJSON("data/raw/instafake/realAccountData.json"))

d2 <- data.frame(
  has_profile_pic      = d2_raw$userHasProfilPic,
  username_length      = d2_raw$usernameLength,
  username_digit_ratio = round(d2_raw$usernameDigitCount / d2_raw$usernameLength, 2),
  fullname_words       = NA,                     # InstaFake has no full name
  fullname_digit_ratio = NA,
  name_equals_username = NA,
  bio_length           = d2_raw$userBiographyLength,
  has_external_url     = NA,                     # not in this file
  is_private           = d2_raw$userIsPrivate,
  posts                = d2_raw$userMediaCount,
  followers            = d2_raw$userFollowerCount,
  following            = d2_raw$userFollowingCount,
  source               = "d2_instafake_fake",
  original_label       = ifelse(d2_raw$isFake == 1, "fake", "real"),
  label                = ifelse(d2_raw$isFake == 1, 2, 0)      # fake -> 2 (Fake)
)


# --------------------------------------------------------------
#  D3: InstaFake "automated" dataset (bot vs normal accounts)
#  Bots are labelled SUSPICIOUS (1)
# --------------------------------------------------------------
auto     <- fromJSON("data/raw/instafake/automatedAccountData.json")
non_auto <- fromJSON("data/raw/instafake/nonautomatedAccountData.json")
cols <- c("userMediaCount", "userFollowerCount", "userFollowingCount", "userHasExternalUrl",
          "userBiographyLength", "usernameLength", "usernameDigitCount", "automatedBehaviour")
d3_raw <- rbind(auto[, cols], non_auto[, cols])  # keep only the columns we need

d3 <- data.frame(
  has_profile_pic      = NA,                     # not in this file
  username_length      = d3_raw$usernameLength,
  username_digit_ratio = round(d3_raw$usernameDigitCount / d3_raw$usernameLength, 2),
  fullname_words       = NA,
  fullname_digit_ratio = NA,
  name_equals_username = NA,
  bio_length           = d3_raw$userBiographyLength,
  has_external_url     = d3_raw$userHasExternalUrl,
  is_private           = NA,                     # not in this file
  posts                = d3_raw$userMediaCount,
  followers            = d3_raw$userFollowerCount,
  following            = d3_raw$userFollowingCount,
  source               = "d3_instafake_automated",
  original_label       = ifelse(d3_raw$automatedBehaviour == 1, "automated", "non_automated"),
  label                = ifelse(d3_raw$automatedBehaviour == 1, 1, 0)  # bot -> 1 (Suspicious)
)


# --------------------------------------------------------------
#  The SAME cleaning steps for every dataset
# --------------------------------------------------------------
# Helper: TRUE if the value is empty (allowed) or between low and high
in_range  <- function(x, low, high) is.na(x) | (x >= low & x <= high)
is_binary <- function(x) is.na(x) | x %in% c(0, 1)

clean_dataset <- function(df) {
  rows_before <- nrow(df)

  # 1. Remove rows with no label or no followers / following / posts
  df <- df %>% filter(!is.na(label), !is.na(followers), !is.na(following), !is.na(posts))

  # 2. Remove impossible values (data errors)
  df <- df %>% filter(
    followers >= 0, posts >= 0,
    in_range(following, 0, 7500),                # Instagram limit: follow max 7,500
    in_range(bio_length, 0, 150),                # Instagram limit: bio max 150 characters
    in_range(username_length, 0, 30),            # Instagram limit: username max 30
    in_range(fullname_words, 0, Inf),
    in_range(username_digit_ratio, 0, 1),        # a ratio must be between 0 and 1
    in_range(fullname_digit_ratio, 0, 1),
    is_binary(has_profile_pic), is_binary(name_equals_username),
    is_binary(has_external_url), is_binary(is_private),
    label %in% c(0, 1, 2)
  )
  rows_valid <- nrow(df)

  # 3. Remove exact duplicate rows
  df <- distinct(df)

  cat("\n", df$source[1], "\n")
  cat("  rows before:", rows_before, "\n")
  cat("  removed (missing or impossible values):", rows_before - rows_valid, "\n")
  cat("  removed (duplicates):", rows_valid - nrow(df), "\n")
  cat("  rows after:", nrow(df), "\n")
  print(table(label = df$label))
  return(df)
}

d1_clean <- clean_dataset(d1)
d2_clean <- clean_dataset(d2)
d3_clean <- clean_dataset(d3)


# --------------------------------------------------------------
#  Save the cleaned files (empty cells = column not in that dataset)
# --------------------------------------------------------------
dir.create("data/processed", showWarnings = FALSE)
write.csv(d1_clean, "data/processed/cleaned_d1.csv", row.names = FALSE, na = "")
write.csv(d2_clean, "data/processed/cleaned_d2.csv", row.names = FALSE, na = "")
write.csv(d3_clean, "data/processed/cleaned_d3.csv", row.names = FALSE, na = "")

cat("\nSaved 3 cleaned files in data/processed/\n")
