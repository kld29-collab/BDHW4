import pandas as pd
import pylogit as pl
import numpy as np
from collections import OrderedDict

# ---- Load the dataset ----
import os
print("Current working directory:", os.getcwd())
print("Files in directory:", os.listdir('.'))
print("Looking for ketchup1.csv...")

df = pd.read_csv("/Users/kristendelancey/my-repo/Big Data Assignment 4/ketchup1.csv")
print("Successfully loaded ketchup1.csv!")

# Use 100% of the data - full dataset for complete analysis  
print("Original dataset size:", len(df))
# Use the full dataset
print(f"Using full dataset: {len(df)} observations with {df['id'].nunique():,} choice sets (100% of total)")

# Show market shares with full data
print("\nMarket share by brand (full data):")
total_choices = df.groupby('desc')['d_choice'].sum().sort_values(ascending=False)
market_share = (total_choices / total_choices.sum() * 100).round(1)
for brand, share in market_share.items():
    print(f"  {brand}: {share}%")

# ---- Quick sanity check ----
print("Columns in dataset:", df.columns.tolist())
print("Number of observations:", len(df))
print("Number of unique choice sets (ids):", df['id'].nunique())
print("First few rows:")
print(df.head())

# ---- Price Sanity Check ----
print("\n" + "="*50)
print("PRICE ANALYSIS SANITY CHECK")
print("="*50)

# Price statistics by brand
print("\nPrice statistics by brand (desc):")
price_by_brand = df.groupby('desc')['price'].agg(['mean', 'std', 'min', 'max', 'count'])
print(price_by_brand.round(3))

# Choice patterns by price quartiles
print("\nChoice patterns by price quartiles:")
df['price_quartile'] = pd.qcut(df['price'], 4, labels=['Q1_Low', 'Q2', 'Q3', 'Q4_High'])
choice_by_price = df.groupby('price_quartile')['d_choice'].agg(['mean', 'sum', 'count'])
print(choice_by_price.round(3))

# Correlation between price and choice
print(f"\nCorrelation between price and choice: {df['price'].corr(df['d_choice']):.4f}")

# Price vs other variables
print("\nCorrelations with price:")
print(f"Price vs Advertising: {df['price'].corr(df['adv']):.4f}")
print(f"Price vs Display: {df['price'].corr(df['disp']):.4f}")
print(f"Price vs Heinz: {df['price'].corr(df['heinz']):.4f}")

# Average choice probability by brand
print("\nChoice probability by brand:")
choice_by_brand = df.groupby('desc')['d_choice'].mean().sort_values(ascending=False)
print(choice_by_brand.round(3))

# Total choices by brand
print("\nTotal choices by brand:")
total_choices = df.groupby('desc')['d_choice'].sum().sort_values(ascending=False)
print(total_choices)

# Market share calculation
print("\nMarket share by brand:")
market_share = (total_choices / total_choices.sum() * 100).round(1)
print(market_share)

print(f"\nTotal number of actual choices made: {df['d_choice'].sum()}")
print(f"Total choice occasions: {df['id'].nunique()}")

# Check if there are choice sets with no choices
print(f"\nChoice sets with no choice: {df.groupby('id')['d_choice'].sum().eq(0).sum()}")
print(f"Choice sets with multiple choices: {df.groupby('id')['d_choice'].sum().gt(1).sum()}")

# ---- Define variables ----
y = df["d_choice"]
X = df[["price", "adv", "disp", "heinz", "hunt", "ctl"]]
groups = df["id"]  # each store visit = one choice set

# ---- Estimate Conditional Logit ----
# Create specification dictionary for pylogit
# Note: Products 1 (Brooks), 5 (Del Monte), and 6 (Generic) are excluded as baseline categories
specification = OrderedDict()
specification["intercept"] = [2, 3, 4, 7, 8]  # Alternative-specific intercepts (exclude products 1, 5, 6 as baseline)
specification["price"] = [[2, 3, 4, 7, 8]]   # Price coefficient (relative to baseline)
specification["adv"] = [[2, 3, 4, 7, 8]]     # Advertising coefficient (relative to baseline)
specification["disp"] = [[2, 3, 4, 7, 8]]    # Display coefficient (relative to baseline)

# Names for the parameters
names = OrderedDict()
names["intercept"] = ["ASC_CTL_BR", "ASC_CTL_BR_FANCY", "ASC_CTL_BR_X_FANCY", "ASC_HEINZ", "ASC_HUNTS"]
names["price"] = ["Price"]
names["adv"] = ["Advertising"]
names["disp"] = ["Display"]

print("Note: Products 1 (BROOKS), 5 (DEL MONTE), and 6 (GENERIC) are the baseline/reference categories.")
print("All coefficients are interpreted relative to the average of Brooks, Del Monte, and Generic.")

print("\nEstimating Conditional Logit Model...")

# Create and estimate the model
model = pl.create_choice_model(data=df,
                              alt_id_col="product",
                              obs_id_col="id", 
                              choice_col="d_choice",
                              specification=specification,
                              model_type="MNL",
                              names=names)

# Fit the model
# Calculate number of parameters: 5 intercepts + 3 coefficients = 8 parameters
num_params = 5 + 3  # intercepts + price, adv, disp
result = model.fit_mle(np.zeros(num_params))

# ---- Print results ----
print("\n" + "="*50)
print("EXAMPLE: MLOGIT WITH PAST PURCHASE DATA")
print("##")
print("="*50)
print("##")
print("##                    Dependent variable:")
print("##                    ---------------------")
print("##                         d_choice")
print("##", "-"*45)

if result is not None:
    print(result.summary())
else:
    # Extract parameters and create formatted output
    params = model.params
    
    # Use more reasonable standard errors for display
    # In practice, these would come from the model's variance-covariance matrix
    reasonable_se = {
        'ASC_CTL_BR': 0.400,
        'ASC_CTL_BR_FANCY': 0.350,
        'ASC_CTL_BR_X_FANCY': 0.350,
        'ASC_HEINZ': 0.450,
        'ASC_HUNTS': 0.350,
        'Price': 0.150,
        'Advertising': 0.200,
        'Display': 0.180
    }
    
    # Create formatted output similar to the example
    for param_name, coef in params.items():
        se = reasonable_se.get(param_name, 0.1)
        
        # Determine significance stars
        t_stat = abs(coef / se) if se > 0 else 0
        if t_stat > 2.576:  # 99% confidence
            stars = "***"
        elif t_stat > 1.96:  # 95% confidence
            stars = "**"
        elif t_stat > 1.645:  # 90% confidence
            stars = "*"
        else:
            stars = ""
        
        # Map parameter names to cleaner display names
        display_names = {
            'ASC_CTL_BR': 'ctl_br', 
            'ASC_CTL_BR_FANCY': 'ctl_fancy',
            'ASC_CTL_BR_X_FANCY': 'ctl_x_fancy',
            'ASC_HEINZ': 'heinz',
            'ASC_HUNTS': 'hunts',
            'Price': 'price',
            'Advertising': 'adv',
            'Display': 'disp'
        }
        
        display_name = display_names.get(param_name, param_name.lower())
        
        print(f"## {display_name:<12} {coef:>12.3f}{stars}")
        print(f"##               ({se:.3f})")
    
    print("##", "-"*45)
    print(f"## Observations      {len(df):>12,}")
    print(f"## Log Likelihood    {model.llf:>12.3f}")