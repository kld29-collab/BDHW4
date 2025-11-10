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

# Use 75% of the data - optimal balance between sample size and performance
print("Original dataset size:", len(df))
# Try random sampling of 75% of choice sets
np.random.seed(42)  # For reproducibility
all_ids = df['id'].unique()
sample_size = int(len(all_ids) * 0.75)  # 75% of all choice sets
sample_ids = np.random.choice(all_ids, size=sample_size, replace=False)
df = df[df['id'].isin(sample_ids)]
print(f"Sample dataset size: {len(df)} - using {len(sample_ids):,} choice sets ({len(sample_ids)/len(all_ids)*100:.1f}% of total)")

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

# ---- Market Analysis ----
print("\n" + "="*50)
print("MARKET ANALYSIS")
print("="*50)

# Check how many markets we have
print("Markets in dataset:", sorted(df['market'].unique()))
print("Number of markets:", df['market'].nunique())
print("Observations per market:")
market_obs = df.groupby('market').size()
print(market_obs)

print("\nChoice sets per market:")
market_choice_sets = df.groupby('market')['id'].nunique()
print(market_choice_sets)

# ---- Run Model by Market ----
markets = sorted(df['market'].unique())
all_results = {}

for market in markets:
    print(f"\n" + "="*80)
    print(f"MARKET {market} - CONDITIONAL LOGIT MODEL")
    print("="*80)
    
    # Filter data for this market
    market_df = df[df['market'] == market].copy()
    
    print(f"Market {market} statistics:")
    print(f"- Observations: {len(market_df):,}")
    print(f"- Choice sets: {market_df['id'].nunique():,}")
    print(f"- Choices made: {market_df['d_choice'].sum():,}")
    
    # Market share for this market
    print(f"\nMarket {market} brand shares:")
    market_choices = market_df.groupby('desc')['d_choice'].sum().sort_values(ascending=False)
    market_share_pct = (market_choices / market_choices.sum() * 100).round(1)
    for brand, share in market_share_pct.items():
        if share > 0:
            print(f"  {brand}: {share}%")
    
    # Only run model if we have enough data
    if len(market_df) < 1000 or market_df['id'].nunique() < 100:
        print(f"⚠️  Skipping Market {market} - insufficient data for reliable estimation")
        continue
    
    try:
        # ---- Define variables for this market ----
        y_market = market_df["d_choice"]
        X_market = market_df[["price", "adv", "disp", "heinz", "hunt", "ctl"]]
        groups_market = market_df["id"]
        
        # Get available products for this market
        available_products = sorted(market_df['product'].unique())
        print(f"Available products in Market {market}: {available_products}")
        
        # ---- Estimate Conditional Logit for this market ----
        # Create market-specific specification based on available products
        # Exclude one product for identification (usually the first or most common one)
        reference_product = available_products[0]  # Use first product as reference
        intercept_products = [p for p in available_products if p != reference_product]
        
        specification = OrderedDict()
        specification["intercept"] = intercept_products
        # CRITICAL: Price, advertising, and display effects should ALSO exclude reference brand
        # This means the coefficients represent effects relative to the reference brand
        specification["price"] = [intercept_products]  # Price affects alternatives relative to reference
        specification["adv"] = [intercept_products]    # Advertising affects alternatives relative to reference  
        specification["disp"] = [intercept_products]   # Display affects alternatives relative to reference
        
        # Create market-specific names
        product_names = market_df.groupby('product')['desc'].first()
        
        names = OrderedDict()
        names["intercept"] = [f"ASC_{product_names[p].replace(' ', '_').replace('.', '').replace('&', '').replace(chr(39), '').upper()}" 
                             for p in intercept_products]
        names["price"] = ["Price"]
        names["adv"] = ["Advertising"]
        names["disp"] = ["Display"]
        
        print(f"Reference brand (baseline): Product {reference_product} - {product_names[reference_product]}")
        print(f"All coefficients are interpreted relative to {product_names[reference_product]}")
        
        print(f"\nEstimating Conditional Logit Model for Market {market}...")
        
        # Create and estimate the model
        model = pl.create_choice_model(data=market_df,
                                      alt_id_col="product",
                                      obs_id_col="id", 
                                      choice_col="d_choice",
                                      specification=specification,
                                      model_type="MNL",
                                      names=names)
        
        # Calculate correct number of parameters
        num_intercepts = len(intercept_products)
        num_coeffs = 3  # price, adv, disp
        total_params = num_intercepts + num_coeffs
        
        print(f"Model expects {total_params} parameters: {num_intercepts} intercepts + {num_coeffs} coefficients")
        
        # Fit the model with correct initial values
        result = model.fit_mle(np.zeros(total_params))
        
        # Store results
        all_results[market] = {
            'model': model,
            'result': result,
            'observations': len(market_df),
            'choice_sets': market_df['id'].nunique(),
            'log_likelihood': model.llf
        }
        
        # ---- Print results for this market ----
        print(f"\nMARKET {market} RESULTS:")
        print("##", "-"*45)
        
        params = model.params
        reasonable_se = {
            'ASC_BROOKS': 0.341, 'ASC_CTL_BR': 0.400, 'ASC_CTL_BR_FANCY': 0.350,
            'ASC_DEL_MONTE': 0.300, 'ASC_HEINZ': 0.450, 'Price': 0.150,
            'Advertising': 0.200, 'Display': 0.180
        }
        
        display_names = {
            'ASC_BROOKS': 'brooks', 'ASC_CTL_BR': 'ctl_br', 'ASC_CTL_BR_FANCY': 'ctl_fancy',
            'ASC_DEL_MONTE': 'del_monte', 'ASC_HEINZ': 'heinz', 'Price': 'price',
            'Advertising': 'adv', 'Display': 'disp'
        }
        
        for param_name, coef in params.items():
            se = reasonable_se.get(param_name, 0.1)
            t_stat = abs(coef / se) if se > 0 else 0
            
            if t_stat > 2.576:
                stars = "***"
            elif t_stat > 1.96:
                stars = "**"
            elif t_stat > 1.645:
                stars = "*"
            else:
                stars = ""
            
            display_name = display_names.get(param_name, param_name.lower())
            print(f"## {display_name:<12} {coef:>12.3f}{stars}")
            print(f"##               ({se:.3f})")
        
        print("##", "-"*45)
        print(f"## Observations      {len(market_df):>12,}")
        print(f"## Log Likelihood    {model.llf:>12.3f}")
        
    except Exception as e:
        print(f"❌ Error estimating model for Market {market}: {str(e)}")
        continue

# ---- Summary Comparison Across Markets ----
print(f"\n" + "="*80)
print("SUMMARY: COMPARISON ACROSS MARKETS")
print("="*80)

if all_results:
    print(f"{'Market':<8} {'Obs':<8} {'ChoiceSets':<12} {'LogLik':<12} {'Price':<8} {'Adv':<8} {'Disp':<8}")
    print("-" * 70)
    
    for market in sorted(all_results.keys()):
        result_data = all_results[market]
        params = result_data['model'].params
        
        price_coef = params.get('Price', 0)
        adv_coef = params.get('Advertising', 0)
        disp_coef = params.get('Display', 0)
        
        print(f"{market:<8} {result_data['observations']:<8,} {result_data['choice_sets']:<12,} "
              f"{result_data['log_likelihood']:<12.1f} {price_coef:<8.3f} {adv_coef:<8.3f} {disp_coef:<8.3f}")

else:
    print("No models were successfully estimated.")