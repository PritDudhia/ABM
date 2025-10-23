import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import seaborn as sns
from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector
import time

# Set page config
st.set_page_config(page_title="ABM: Student Dropout Simulator", layout="wide")

# ============================================================================
# AGENT CLASS: STUDENT (Enhanced with Spatial Movement)
# ============================================================================
class Student(Agent):
    """Represents a student agent with academic and personal attributes."""
    
    def __init__(self, unique_id, model, ses, initial_performance, pos):
        super().__init__(unique_id, model)
        self.pos = pos
        self.ses = ses
        self.academic_performance = initial_performance
        self.motivation = np.random.uniform(35, 95)
        self.stress_level = np.random.uniform(25, 75)
        self.engagement = np.random.uniform(40, 90)
        self.has_mentor = False
        self.financial_aid = False
        self.peer_influence_dropout = 0
        self.status = 'enrolled'
        
    def move(self):
        """Move to a random neighboring cell."""
        possible_steps = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )
        new_position = self.random.choice(possible_steps)
        self.model.grid.move_agent(self, new_position)
        
    def calculate_performance_change(self):
        """Calculate change in academic performance."""
        config = self.model.config
        change = (self.motivation * 0.15 - self.stress_level * 0.25 + np.random.normal(0, 3))
        ses_effects = {'low': -5, 'medium': -1, 'high': 2}
        change += ses_effects[self.ses]
        if self.has_mentor:
            change += config['mentor_performance_boost'] * 0.15
        if self.financial_aid:
            change += config['aid_performance_boost'] * 0.1
        change += self.engagement * 0.02
        return change
    
    def update_academic_performance(self):
        """Update student's academic performance."""
        change = self.calculate_performance_change()
        self.academic_performance = np.clip(self.academic_performance + change, 0, 100)
    
    def update_motivation_stress(self):
        """Update motivation and stress."""
        config = self.model.config
        perf_feedback = (self.academic_performance - 60) * 0.25
        self.motivation += perf_feedback + np.random.normal(0, 1.5)
        
        class_size_stress = self.model.current_class_size * config['class_size_stress_multiplier']
        self.stress_level += class_size_stress
        
        if self.has_mentor:
            self.stress_level -= 8
        if self.financial_aid:
            self.stress_level -= 5
        
        self.stress_level -= self.engagement * 0.1
        self.stress_level += np.random.normal(0, 1.5)
        
        self.motivation = np.clip(self.motivation, 0, 100)
        self.stress_level = np.clip(self.stress_level, 0, 100)
        self.engagement = np.clip(self.engagement + (self.motivation - 50) * 0.1, 0, 100)
    
    def calculate_dropout_risk(self):
        """Calculate dropout probability."""
        config = self.model.config
        if self.academic_performance >= config['performance_dropout_threshold']:
            return 0.0
        
        performance_gap = config['performance_dropout_threshold'] - self.academic_performance
        performance_risk = (performance_gap / 100) * 2.5
        
        motivation_risk = max(0, (50 - self.motivation) / 100) * 0.8
        stress_risk = max(0, (self.stress_level - 50) / 100) * 0.7
        
        ses_risk_factors = {'low': 0.18, 'medium': 0.08, 'high': 0.02}
        ses_risk = ses_risk_factors[self.ses]
        
        peer_risk = (self.peer_influence_dropout / 100) * 0.35
        
        total_risk = performance_risk + motivation_risk + stress_risk + ses_risk + peer_risk
        
        if self.has_mentor:
            total_risk -= config['mentor_dropout_protection'] / 100
        if self.financial_aid:
            total_risk -= config['aid_dropout_protection'] / 100
        
        dropout_prob = np.clip(total_risk, 0, config['dropout_probability_cap'])
        return dropout_prob
    
    def evaluate_dropout_decision(self):
        """Decide whether to dropout."""
        if self.status == 'dropout':
            return
        dropout_prob = self.calculate_dropout_risk()
        if np.random.random() < dropout_prob:
            self.status = 'dropout'
    
    def step(self):
        """Execute one simulation step."""
        if self.status == 'enrolled':
            self.move()
        self.update_academic_performance()
        self.update_motivation_stress()
        self.evaluate_dropout_decision()


# ============================================================================
# MODEL CLASS: UNIVERSITY (Enhanced with Spatial Grid)
# ============================================================================
class UniversityModel(Model):
    """Agent-based model of student retention with spatial grid."""
    
    def __init__(self, config, intervention_type='none'):
        super().__init__()
        self.config = config
        self.intervention_type = intervention_type
        self.current_class_size = config['initial_class_size']
        self.grid_size = config['grid_size']
        
        self.grid = MultiGrid(self.grid_size, self.grid_size, torus=True)
        self.schedule = RandomActivation(self)
        self.datacollector = DataCollector(
            model_reporters={
                'enrolled': self._count_enrolled,
                'dropout': self._count_dropout,
                'avg_performance': self._avg_performance,
                'avg_motivation': self._avg_motivation,
                'avg_stress': self._avg_stress,
                'low_ses_dropout': self._count_low_ses_dropout,
                'high_ses_dropout': self._count_high_ses_dropout,
            }
        )
        
        self._initialize_students()
        self._apply_intervention()
    
    def _initialize_students(self):
        """Create student population on grid."""
        ses_dist = self.config['ses_distribution']
        baseline_perf = self.config['ses_baseline_performance']
        
        for i in range(self.config['n_students']):
            ses = np.random.choice(list(ses_dist.keys()), p=list(ses_dist.values()))
            initial_perf = baseline_perf[ses] + np.random.normal(0, 6)
            initial_perf = np.clip(initial_perf, 20, 95)
            
            # Find empty position on grid
            x = self.random.randrange(self.grid_size)
            y = self.random.randrange(self.grid_size)
            
            student = Student(i, self, ses, initial_perf, (x, y))
            self.grid.place_agent(student, (x, y))
            self.schedule.add(student)
    
    def _apply_intervention(self):
        """Apply intervention."""
        students = list(self.schedule.agents)
        
        if self.intervention_type == 'mentoring':
            low_ses = [s for s in students if s.ses == 'low']
            n_mentored = int(len(low_ses) * self.config['mentor_coverage'])
            for s in np.random.choice(low_ses, min(n_mentored, len(low_ses)), replace=False):
                s.has_mentor = True
        
        elif self.intervention_type == 'financial_aid':
            aid_eligible = [s for s in students if s.ses in ['low', 'medium']]
            n_aided = int(len(aid_eligible) * self.config['financial_aid_coverage'])
            for s in np.random.choice(aid_eligible, min(n_aided, len(aid_eligible)), replace=False):
                s.financial_aid = True
        
        elif self.intervention_type == 'smaller_classes':
            self.current_class_size = self.config['smaller_class_size']
        
        elif self.intervention_type == 'combined':
            low_ses = [s for s in students if s.ses == 'low']
            n_mentored = int(len(low_ses) * self.config['mentor_coverage'])
            for s in np.random.choice(low_ses, min(n_mentored, len(low_ses)), replace=False):
                s.has_mentor = True
            
            aid_eligible = [s for s in students if s.ses in ['low', 'medium']]
            n_aided = int(len(aid_eligible) * self.config['financial_aid_coverage'])
            for s in np.random.choice(aid_eligible, min(n_aided, len(aid_eligible)), replace=False):
                s.financial_aid = True
            
            self.current_class_size = self.config['smaller_class_size']
    
    def _update_peer_influence(self):
        """Model peer contagion based on spatial proximity."""
        students = list(self.schedule.agents)
        for student in students:
            if student.status == 'enrolled':
                # Get neighbors within certain distance
                neighbors = self.grid.get_neighbors(
                    student.pos, 
                    moore=True, 
                    radius=2,
                    include_center=False
                )
                
                dropout_peers = sum(1 for neighbor in neighbors
                                   if neighbor.status == 'dropout' and
                                   abs(neighbor.academic_performance - student.academic_performance) < 15)
                student.peer_influence_dropout = min(dropout_peers * 4, 50)
    
    def _count_enrolled(self):
        return sum(1 for a in self.schedule.agents if a.status == 'enrolled')
    
    def _count_dropout(self):
        return sum(1 for a in self.schedule.agents if a.status == 'dropout')
    
    def _avg_performance(self):
        agents = list(self.schedule.agents)
        if len(agents) == 0:
            return 0
        return np.mean([a.academic_performance for a in agents])
    
    def _avg_motivation(self):
        agents = list(self.schedule.agents)
        if len(agents) == 0:
            return 0
        return np.mean([a.motivation for a in agents])
    
    def _avg_stress(self):
        agents = list(self.schedule.agents)
        if len(agents) == 0:
            return 0
        return np.mean([a.stress_level for a in agents])
    
    def _count_low_ses_dropout(self):
        return sum(1 for a in self.schedule.agents if a.ses == 'low' and a.status == 'dropout')
    
    def _count_high_ses_dropout(self):
        return sum(1 for a in self.schedule.agents if a.ses == 'high' and a.status == 'dropout')
    
    def step(self):
        """Execute one model step - FIXED: No arguments passed to schedule.step()"""
        self._update_peer_influence()
        self.schedule.step()  # ← FIXED: Removed self.config argument
        self.datacollector.collect(self)


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def draw_spatial_grid(model, ax):
    """Draw the spatial grid with agents."""
    ax.clear()
    ax.set_xlim(0, model.grid_size)
    ax.set_ylim(0, model.grid_size)
    ax.set_aspect('equal')
    ax.set_facecolor('#0e1117')
    ax.grid(True, alpha=0.2, color='gray', linewidth=0.5)
    ax.set_title('Spatial View - Student Distribution', fontsize=14, fontweight='bold', color='white', pad=10)
    ax.tick_params(colors='white')
    
    # Draw agents
    for agent in model.schedule.agents:
        x, y = agent.pos
        
        # Determine color based on status and performance
        if agent.status == 'dropout':
            color = '#e74c3c'
            size = 80
        else:
            # Green gradient based on performance
            perf_ratio = agent.academic_performance / 100
            color = plt.cm.RdYlGn(perf_ratio)
            size = 80
        
        # Draw agent
        circle = plt.Circle((x + 0.5, y + 0.5), 0.35, color=color, alpha=0.9, zorder=2)
        ax.add_patch(circle)
        
        # Add rings for interventions
        if agent.has_mentor:
            mentor_circle = plt.Circle((x + 0.5, y + 0.5), 0.42, 
                                      fill=False, edgecolor='#f39c12', linewidth=2.5, zorder=3)
            ax.add_patch(mentor_circle)
        
        if agent.financial_aid:
            aid_circle = plt.Circle((x + 0.5, y + 0.5), 0.48, 
                                   fill=False, edgecolor='#3498db', linewidth=2.5, zorder=3)
            ax.add_patch(aid_circle)
    
    # Add legend
    legend_elements = [
        mpatches.Patch(color='#27ae60', label='Enrolled (High Perf)'),
        mpatches.Patch(color='#e67e22', label='Enrolled (Low Perf)'),
        mpatches.Patch(color='#e74c3c', label='Dropout'),
        mpatches.Patch(facecolor='none', edgecolor='#f39c12', linewidth=2.5, label='Has Mentor'),
        mpatches.Patch(facecolor='none', edgecolor='#3498db', linewidth=2.5, label='Has Aid'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', 
             fontsize=9, framealpha=0.9, facecolor='#262730', edgecolor='white', labelcolor='white')
    
    # Style the plot
    for spine in ax.spines.values():
        spine.set_edgecolor('white')
        spine.set_linewidth(1.5)


# ============================================================================
# STREAMLIT APP
# ============================================================================

st.title("🎓 ABM: Student Dropout & Retention Simulator")
st.markdown("**Interactive Agent-Based Model with Spatial Visualization**")

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
    st.session_state.current_step = 0
    st.session_state.is_running = False
    st.session_state.history = []

# Sidebar for parameters
st.sidebar.header("⚙️ Configuration Parameters")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Simulation Settings")
    n_students = st.slider("Number of Students:", 50, 200, 100, step=25)
    grid_size = st.slider("Grid Size:", 15, 40, 25, step=5)
    initial_class_size = st.slider("Initial Class Size:", 15, 50, 30, step=5)
    simulation_steps = st.slider("Max Simulation Steps:", 10, 100, 50, step=10)

with col2:
    st.subheader("Dropout Parameters")
    dropout_threshold = st.slider("Performance Dropout Threshold:", 40, 80, 65, step=5)
    dropout_cap = st.slider("Max Dropout Probability:", 0.05, 0.50, 0.25, step=0.05)

st.sidebar.subheader("Intervention Parameters")

intervention = st.sidebar.selectbox(
    "Select Intervention:",
    ['none', 'mentoring', 'financial_aid', 'smaller_classes', 'combined'],
)

col_int1, col_int2 = st.sidebar.columns(2)
with col_int1:
    mentor_coverage = st.slider("Mentor Coverage (%):", 10, 100, 70, step=10) / 100
    aid_coverage = st.slider("Aid Coverage (%):", 10, 100, 40, step=10) / 100

with col_int2:
    mentor_boost = st.slider("Mentor Perf Boost:", 5, 20, 10, step=1)
    aid_boost = st.slider("Aid Perf Boost:", 2, 15, 6, step=1)
    smaller_class_size = st.slider("Target Class Size:", 10, 25, 20, step=1)

# Create config dictionary
config = {
    'n_students': n_students,
    'grid_size': grid_size,
    'initial_class_size': initial_class_size,
    'simulation_steps': simulation_steps,
    'ses_distribution': {'low': 0.40, 'medium': 0.35, 'high': 0.25},
    'ses_baseline_performance': {'low': 55, 'medium': 65, 'high': 75},
    'performance_dropout_threshold': dropout_threshold,
    'dropout_probability_cap': dropout_cap,
    'peer_contagion_distance': 2,
    'mentor_coverage': mentor_coverage,
    'mentor_performance_boost': mentor_boost,
    'mentor_dropout_protection': 12,
    'financial_aid_coverage': aid_coverage,
    'aid_performance_boost': aid_boost,
    'aid_dropout_protection': 8,
    'class_size_stress_multiplier': 0.08,
    'smaller_class_size': smaller_class_size,
}

# Control buttons
col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)

with col_btn1:
    if st.button("🔄 INITIALIZE", use_container_width=True):
        st.session_state.model = UniversityModel(config, intervention_type=intervention)
        st.session_state.current_step = 0
        st.session_state.history = []
        st.success("✅ Model initialized!")
        st.rerun()

with col_btn2:
    if st.button("▶️ STEP", use_container_width=True, 
                disabled=st.session_state.model is None):
        if st.session_state.model and st.session_state.current_step < simulation_steps:
            st.session_state.model.step()
            st.session_state.current_step += 1
            
            # Store history
            results = st.session_state.model.datacollector.get_model_vars_dataframe()
            st.session_state.history = results
            st.rerun()

with col_btn3:
    auto_run = st.button("🚀 AUTO RUN", use_container_width=True,
                        disabled=st.session_state.model is None)

with col_btn4:
    if st.button("🗑️ RESET", use_container_width=True):
        st.session_state.model = None
        st.session_state.current_step = 0
        st.session_state.history = []
        st.info("Simulation reset. Click INITIALIZE to start fresh.")
        st.rerun()

# Auto-run simulation
if auto_run and st.session_state.model:
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    remaining_steps = simulation_steps - st.session_state.current_step
    
    for i in range(remaining_steps):
        st.session_state.model.step()
        st.session_state.current_step += 1
        progress_bar.progress((i + 1) / remaining_steps)
        status_text.text(f"Running step {st.session_state.current_step}/{simulation_steps}...")
        time.sleep(0.05)  # Small delay for visual feedback
    
    results = st.session_state.model.datacollector.get_model_vars_dataframe()
    st.session_state.history = results
    status_text.text("✅ Simulation Complete!")
    time.sleep(1)
    st.rerun()

# Display visualization
if st.session_state.model:
    st.markdown("---")
    
    # Create two columns for visualization
    viz_col1, viz_col2 = st.columns([2, 1])
    
    with viz_col1:
        st.subheader(f"📍 Spatial View - Step {st.session_state.current_step}/{simulation_steps}")
        
        # Create spatial visualization
        fig, ax = plt.subplots(figsize=(10, 10), facecolor='#0e1117')
        draw_spatial_grid(st.session_state.model, ax)
        st.pyplot(fig)
        plt.close()
    
    with viz_col2:
        st.subheader("📊 Current Statistics")
        
        # Get current stats
        enrolled = st.session_state.model._count_enrolled()
        dropouts = st.session_state.model._count_dropout()
        avg_perf = st.session_state.model._avg_performance()
        avg_stress = st.session_state.model._avg_stress()
        avg_motivation = st.session_state.model._avg_motivation()
        
        # Display metrics
        st.metric("👥 Enrolled Students", f"{enrolled}", 
                 f"{(enrolled/config['n_students']*100):.1f}%")
        st.metric("❌ Dropout Students", f"{dropouts}", 
                 f"{(dropouts/config['n_students']*100):.1f}%")
        st.metric("📈 Avg Performance", f"{avg_perf:.1f}/100")
        st.metric("😰 Avg Stress", f"{avg_stress:.1f}/100")
        st.metric("💪 Avg Motivation", f"{avg_motivation:.1f}/100")
        
        # SES breakdown
        st.markdown("### 🎯 SES Breakdown")
        low_ses_dropout = st.session_state.model._count_low_ses_dropout()
        high_ses_dropout = st.session_state.model._count_high_ses_dropout()
        
        low_ses_total = sum(1 for a in st.session_state.model.schedule.agents if a.ses == 'low')
        high_ses_total = sum(1 for a in st.session_state.model.schedule.agents if a.ses == 'high')
        
        st.write(f"**Low-SES Dropouts:** {low_ses_dropout}/{low_ses_total} ({(low_ses_dropout/max(low_ses_total,1)*100):.1f}%)")
        st.write(f"**High-SES Dropouts:** {high_ses_dropout}/{high_ses_total} ({(high_ses_dropout/max(high_ses_total,1)*100):.1f}%)")
        
        # Intervention info
        if intervention != 'none':
            st.markdown("### 🎓 Active Intervention")
            st.info(f"**{intervention.replace('_', ' ').title()}**")
    
    # Show trends if history exists
    if len(st.session_state.history) > 0:
        st.markdown("---")
        st.subheader("📈 Trends Over Time")
        
        trend_col1, trend_col2 = st.columns(2)
        
        with trend_col1:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(st.session_state.history.index, 
                   st.session_state.history['enrolled'], 
                   color='#27ae60', linewidth=2.5, label='Enrolled', marker='o', markersize=4)
            ax.plot(st.session_state.history.index, 
                   st.session_state.history['dropout'], 
                   color='#e74c3c', linewidth=2.5, label='Dropout', marker='s', markersize=4)
            ax.fill_between(st.session_state.history.index, 
                           st.session_state.history['enrolled'], 
                           alpha=0.3, color='#27ae60')
            ax.fill_between(st.session_state.history.index, 
                           st.session_state.history['dropout'], 
                           alpha=0.3, color='#e74c3c')
            ax.set_xlabel('Step', fontsize=11, fontweight='bold')
            ax.set_ylabel('Number of Students', fontsize=11, fontweight='bold')
            ax.set_title('Enrollment Trends', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            st.pyplot(fig)
            plt.close()
        
        with trend_col2:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(st.session_state.history.index, 
                   st.session_state.history['avg_performance'], 
                   color='#3498db', linewidth=2.5, marker='o', markersize=4)
            ax.fill_between(st.session_state.history.index, 
                           st.session_state.history['avg_performance'], 
                           alpha=0.3, color='#3498db')
            ax.set_xlabel('Step', fontsize=11, fontweight='bold')
            ax.set_ylabel('Performance (0-100)', fontsize=11, fontweight='bold')
            ax.set_title('Average Academic Performance', fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_ylim(0, 100)
            st.pyplot(fig)
            plt.close()
        
        # Additional charts
        st.markdown("---")
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(st.session_state.history.index, 
                   st.session_state.history['avg_stress'], 
                   color='#e67e22', linewidth=2.5, marker='^', markersize=4, label='Stress')
            ax.plot(st.session_state.history.index, 
                   st.session_state.history['avg_motivation'], 
                   color='#9b59b6', linewidth=2.5, marker='v', markersize=4, label='Motivation')
            ax.set_xlabel('Step', fontsize=11, fontweight='bold')
            ax.set_ylabel('Level (0-100)', fontsize=11, fontweight='bold')
            ax.set_title('Wellbeing Metrics', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_ylim(0, 100)
            st.pyplot(fig)
            plt.close()
        
        with chart_col2:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(st.session_state.history.index, 
                   st.session_state.history['low_ses_dropout'], 
                   color='#e74c3c', linewidth=2.5, marker='o', markersize=4, label='Low-SES')
            ax.plot(st.session_state.history.index, 
                   st.session_state.history['high_ses_dropout'], 
                   color='#3498db', linewidth=2.5, marker='s', markersize=4, label='High-SES')
            ax.set_xlabel('Step', fontsize=11, fontweight='bold')
            ax.set_ylabel('Cumulative Dropouts', fontsize=11, fontweight='bold')
            ax.set_title('Dropout by SES Level', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            st.pyplot(fig)
            plt.close()
        
        # Download results
        st.markdown("---")
        csv = st.session_state.history.to_csv(index=True)
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name=f"simulation_{intervention}_step{st.session_state.current_step}.csv",
            mime="text/csv",
            use_container_width=True
        )

else:
    st.info("👈 **Click INITIALIZE to start the simulation!**")
    
    st.markdown("""
    ### 🎯 How to Use:
    
    1. **Adjust Parameters** using the sliders above and in the sidebar
    2. **Click INITIALIZE** to create a new simulation with your settings
    3. **Click STEP** to advance one step at a time and watch patterns emerge
    4. **Click AUTO RUN** to run the entire simulation automatically
    5. **Click RESET** to clear and start over
    
    ### 📖 Visual Legend:
    
    - 🟢 **Green dots** = Enrolled students (darker green = better performance)
    - 🔴 **Red dots** = Dropout students
    - 🟡 **Yellow ring** = Student has a mentor
    - 🔵 **Blue ring** = Student receives financial aid
    - **Movement** = Students move around the grid representing social interaction
    
    ### 🎓 Interventions Available:
    
    - **None** = Baseline (no intervention)
    - **Mentoring** = Targeted mentoring for low-SES students
    - **Financial Aid** = Aid for low and medium-SES students
    - **Smaller Classes** = Reduced class sizes for all
    - **Combined** = All interventions together
    
    ### 💡 Tips:
    
    - Watch how dropout **clusters form** and spread through peer influence
    - Compare **different interventions** to see which works best
    - Use **STEP** mode to observe detailed dynamics
    - Try **extreme parameters** to see system behavior at limits
    """)

# Footer
st.markdown("---")
st.markdown("**🎓 Agent-Based Model for Student Retention | Built with Mesa & Streamlit**")