from pydantic import BaseModel, Field
from typing import Optional
from typing import Dict, Any, List, Optional
import pandas as pd
from pydantic import BaseModel, Field


def get_system_specific_prompts():
    """Return prompts specifically designed for your system's field structure"""

    system_prompt = """You are a nutritional information extractor for a CPG company's regulatory database system.

CRITICAL: Extract data to match these EXACT parameter names and formats:

NUTRITIONAL VALUES (per 100g):
- calorie: calories per 100 grams
- calorie_fats: calories from fats per 100 grams  
- calorie_fats_sat: calories from saturated fats per 100 grams
- fats: total fats in grams per 100g
- fats_sat: saturated fats in grams per 100g
- fats_trans: trans fats in grams per 100g
- fats_polyunsat: polyunsaturated fats in grams per 100g
- fats_monounsat: monounsaturated fats in grams per 100g
- cholesterol: cholesterol in mg per 100g
- sodium: sodium in mg per 100g
- total_carbohydrates: total carbohydrates in grams per 100g
- dietary_fiber: dietary fiber in grams per 100g
- total_sugars: total sugars in grams per 100g
- added_sugars: added sugars in grams per 100g
- protein: protein in grams per 100g
- vitamin_a: vitamin A in IU per 100g
- vitamin_c: vitamin C in mg per 100g
- vitamin_d: vitamin D in IU per 100g
- calcium: calcium in mg per 100g
- iron: iron in mg per 100g
- potassium: potassium in mg per 100g

ALLERGEN INFORMATION (Boolean format):
- dairy_allergen: true if contains milk/dairy, false if absent
- egg_allergen: true if contains eggs, false if absent  
- fish_allergen: true if contains fish, false if absent
- gluten: true if contains gluten, false if absent
- h_gluten_free_ok: true if gluten-free compliant, false if not
- bioengineer_present: true if contains bioengineered ingredients, false if not

IMPORTANT:
- Extract numerical values only (no units in number fields)
- Use boolean true/false format for allergen fields
- Convert all nutritional values to per 100g basis
- For missing values, return null"""

    human_prompt = """Extract nutritional and allergen data from this document to populate our regulatory database system.

Focus on these specific data points:
1. NUTRITIONAL VALUES: calories, fats (total, saturated, trans, poly, mono), cholesterol, sodium, carbohydrates (total, dietary fiber, sugars, added sugars), protein, vitamins (A, C, D), minerals (calcium, iron, potassium)
2. ALLERGEN INFORMATION: dairy, egg, fish, gluten presence, bioengineered ingredients
3. PRODUCT IDENTIFICATION: name, ingredients list

Convert all nutritional values to per 100g basis. Use boolean true/false format for allergen fields.
This data must be regulatory-compliant and database-ready."""

    return system_prompt, human_prompt


class GeneralDescriptionFields(BaseModel):
    """
    A Pydantic model to represent a comprehensive set of nutritional information
    for a food product, including units of measurement in the description.
    """
    supplier_name: Optional[str] = Field(
        None, description="Name of the supplier or manufacturer"
    )
    product_name: Optional[str] = Field(
        None, description="Full product name as shown on package"
    )
    serving_size: Optional[float] = Field(
        None, description="Serving size amount (numeric value)"
    )
    serving_size_uom: Optional[str] = Field(
        None,
        description="Unit of measure for serving size (e.g., 'g', 'ml', 'cup', 'piece')",
    )
    servings_per_container: Optional[int] = Field(
        None, description="Number of servings per container/package"
    )
    # Additional Essential Fields
    ingredients: Optional[str] = Field(
        None, description="Complete ingredients list as written on package"
    )
    were_amounts_per_100g: Optional[bool] = Field(
        None,
        description="True if nutritional values provided are per 100g, False if per serving",
    )
    did_have_to_convert_per_100g: Optional[bool] = Field(
        None, description="True if had to convert values to per 100g"
    )


class GeneralNutrientFields(BaseModel):
    calorie: Optional[float] = Field(
        None, description="Calories (CAL/100G)"
    )
    calorie_fats: Optional[float] = Field(
        None, description="Calories from fats (CAL/100G)"
    )
    calorie_fats_sat: Optional[float] = Field(
        None, description="Calories from Saturated Fats (CAL/100G)"
    )
    fats: Optional[float] = Field(
        None, description="Fats, total (G/100G)"
    )
    fats_sat: Optional[float] = Field(
        None, description="Fats, saturated (G/100G)"
    )
    fats_trans: Optional[float] = Field(
        None, description="Fats - transfatty acids (G/100G)"
    )
    fats_polyunsat: Optional[float] = Field(
        None, description="Fats, polyunsaturated per 100g (G/100G)"
    )
    fats_monounsat: Optional[float] = Field(
        None, description="Fats, monounsaturated (G/100G)"
    )
    cholesterol: Optional[float] = Field(
        None, description="Cholesterol (MG/100G)"
    )
    na: Optional[float] = Field(
        None, description="Sodium (Na) (MG/100G)"
    )
    k: Optional[float] = Field(
        None, description="Potassium (K) (MG/100G)"
    )
    carbohydrates: Optional[float] = Field(
        None, description="Carbohydrates, total (G/100G)"
    )
    fiber: Optional[float] = Field(
        None, description="Fiber (G/100G)"
    )
    sugars: Optional[float] = Field(
        None, description="Sugars (G/100G)"
    )
    added_sugars: Optional[float] = Field(
        None, description="ADDED_SUGARS, total (%)"
    )
    protein: Optional[float] = Field(
        None, description="Protein (G/100G)"
    )

class VitaminFields(BaseModel):
    vit_a: Optional[float] = Field(
        None, description="Vitamin A (retinol and derivatives) (IU/100G)"
    )
    vit_a_lr: Optional[float] = Field(
        None, description="Vitamin A (LR) (retinol and derivatives) (MCG/100G)"
    )
    vit_c: Optional[float] = Field(
        None, description="Vitamin C (ascorbic acid) (MG/100G)"
    )
    ca: Optional[float] = Field(
        None, description="Calcium (Ca) (MG/100G)"
    )
    fe: Optional[float] = Field(
        None, description="Iron (Fe) (MG/100G)"
    )
    vit_d: Optional[float] = Field(
        None, description="Vitamin D (cholecalciferol) (IU/100G)"
    )
    vit_d_lr: Optional[float] = Field(
        None, description="Vitamin D (LR) (cholecalciferol) (MCG/100G)"
    )
    vit_e: Optional[float] = Field(
        None, description="Vitamin E (tocopherol) (IU/100G)"
    )
    vit_e_lr: Optional[float] = Field(
        None, description="Vitamin E (LR) (tocopherol) (MG/100G)"
    )
    vit_k: Optional[float] = Field(
        None, description="Vitamin K (napthoquinone or phylloquinone) (MCG/100G)"
    )
    thiamin: Optional[float] = Field(
        None, description="Vitamin B1 (thiamin) (MG/100G)"
    )
    riboflavin: Optional[float] = Field(
        None, description="Vitamin B2 (riboflavin) (MG/100G)"
    )
    niacin: Optional[float] = Field(
        None, description="Niacin (vitamin B3) (MG/100G)"
    )
    vit_b6: Optional[float] = Field(
        None, description="Vitamin B6 (pyridoxine) (MG/100G)"
    )
    folate: Optional[float] = Field(
        None, description="Folic Acid (MCG/100G)"
    )
    vit_b12: Optional[float] = Field(
        None, description="Vitamin B12 (cobalamin) (MCG/100G)"
    )
    biotin: Optional[float] = Field(
        None, description="d-Biotin (vitamin H) (MCG/100G)"
    )
    pantothenic_acid: Optional[float] = Field(
        None, description="Pantothenic acid (vitamin B5) (MG/100G)"
    )

class OtherNutrientFields(BaseModel):
    i: Optional[float] = Field(
        None, description="Iodine (I) (MCG/100G)"
    )
    mg: Optional[float] = Field(
        None, description="Magnesium (Mg) (MG/100G)"
    )
    zn: Optional[float] = Field(
        None, description="Zinc (Zn) (MG/100G)"
    )
    selenium: Optional[float] = Field(
        None, description="Selenium (MCG/100G)"
    )
    cu: Optional[float] = Field(
        None, description="Copper (Cu) (MG/100G)"
    )
    mn: Optional[float] = Field(
        None, description="Manganese (Mn) (MG/100G)"
    )
    chloride: Optional[float] = Field(
        None, description="Chloride (MG/100G)"
    )
    moisture: Optional[float] = Field(
        None, description="Moisture (G/100G)"
    )
    caffeine: Optional[float] = Field(
        None, description="Caffeine (MG/100G)"
    )
    omega_3: Optional[float] = Field(
        None, description="Omega 3 Fatty Acids (G/GC)"
    )
    omega_6: Optional[float] = Field(
        None, description="Omega 6 Fatty Acids (G/GC)"
    )
    phosphorus: Optional[float] = Field(
        None, description="Phosphorus (MG/100G)"
    )
    chromium: Optional[float] = Field(
        None, description="Chromium (MCG/100G)"
    )
    molybdenum: Optional[float] = Field(
        None, description="Molybdenum (MCG/100G)"
    )
    fiber_insol: Optional[float] = Field(
        None, description="Fiber Insoluble (GM/100G)"
    )
    fiber_sol: Optional[float] = Field(
        None, description="Fiber Soluble (GM/100G)"
    )
    folic_acid_dfe: Optional[float] = Field(
        None, description="Folic Acid mcg DFE (MCG/100G)"
    )

