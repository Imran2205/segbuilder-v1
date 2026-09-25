from dash import html, dcc
import dash_bootstrap_components as dbc

IMG_HEIGHT = 400

def get_segbuilder_layout():
    """
    Returns the layout for the SegBuilder application.

    This layout includes tabs for managing projects, classes, files, and annotations.
    """
    return html.Div(children = [
        # Projects tab - lists all the projects for a user
        dbc.Tabs(id="tabs", active_tab="projects_tab", children = [
            dbc.Tab(tab_id="projects_tab",label="Projects",children=[
                dcc.Markdown("## Select project"),
                html.Div(id="new-project-card",
                        children=dbc.Card([
                            html.H1("+",style={"textAlign":"center","fontSize":"10rem","verticalAlign":"middle"}),
                ],style={"height":"18rem","width": "18rem"}),style={"float":"left","paddingLeft":"20px"}),
                html.Div(id="project-cards",children=[]),
                dbc.Modal(id="create-project-modal",is_open=False, children=[
                    dbc.ModalHeader(dbc.ModalTitle("Create new project")),
                    dbc.ModalBody([
                        dbc.Label("Project name (no spaces)"),
                        dbc.Input(type="text",id="create-project-name-input"),
                        html.Div(dbc.FormText("Project names must start with a letter and contain only letters, numbers, and underscores.",color="danger"),id="create-new-project-name-message",style={"display":"none"})
                    ]),
                    dbc.ModalFooter(
                        dbc.Button("Create",id="create-project-button",color="primary")
                    )
                ])
            ]),

            # Classes tab - lists class labels and colors for a given project
            dbc.Tab(tab_id="classes_tab",label="Classes",children=[
                html.Br(),
                html.H3(id="project-name-display-on-classes"),
                html.Br(),
                dbc.Row([
                    dbc.Col([dbc.Button("Download Label Color Scheme",id="download-label-color-scheme-button"),
                        dcc.Download(id='label-color-scheme-download')
                ],align="start",width="auto"),
                    dbc.Col(dcc.Upload(id="label-color-scheme-upload",multiple=False,children=[
                            'Upload Label Color Scheme File',
                        ],
                        style={
                        'width': '33%',
                        'height': '36px',
                        # 'lineHeight': '60px',
                        'borderWidth': '1px',
                        'borderStyle': 'dashed',
                        'borderRadius': '5px',
                        'textAlign': 'center',
                        'left-margin': '10px'
                        },
                    ),align="start"),
                ]),
                html.Br(),
                dbc.Form(dbc.Row([
                    dbc.Label("New Class label",width="auto"),
                    dbc.Col(
                        dbc.Input(id="class-label-input",placeholder="Enter label for a new class"),
                        className="me-3",
                        width=4
                    ),  
                    dbc.Label("Color",width="auto"),
                    dbc.Col(
                        dbc.Input(
                            type="color",
                            id="class-colorpicker",
                            value="#000000",
                            style={"width": 80, "height": 40},
                        ),width=2
                    ),
                    dbc.Col(dbc.Button("Submit", color="primary",id="new-class-label-button"), width="auto"),       
                ],className="g-2"),style={"marginLeft": "15px","width":"50rem"}),
                html.Br(),
                html.Div(id="label-color-map-display")
            ]),

            # Files tab - lists all the files in a project
            dbc.Tab(tab_id = "files_tab",label="Files",children=[
                dbc.Spinner(html.H3(id="project-name-display-on-files"),color="primary"),
                dcc.Upload(id="file-uploader",multiple=True,accept="image/jpeg,image/png,.sgbdi",children=[
                    'Drag and Drop or Select Image File'
                ],
                style={
                'width': '50%',
                'height': '60px',
                'lineHeight': '60px',
                'borderWidth': '1px',
                'borderStyle': 'dashed',
                'borderRadius': '5px',
                'textAlign': 'center',
                'margin': '10px'
                },
            ),
            dbc.Button(html.I(className="bi bi-arrow-repeat"),id="refresh-button",color="primary"),
            dbc.Button(dbc.Spinner("Download"),id="download-button",color="primary"),
            html.Div(dbc.Spinner(dcc.Download(id="download-zipfile"),color="primary")),

            dcc.Checklist(options=[" Select all"],value=[],id='select-all-checklist'),
            dbc.Toast(id="upload-notify",header="File uploaded",dismissable=True,is_open=False,style={"position": "fixed", "top": 66, "right": 10},),
            dbc.ListGroup(id="file-list-group",children=[]),
            ]),

            # Annotation tab - shows all of the image masks and labels
            dbc.Tab(tab_id = "annotate_tab",label="Annotate",children=[
                html.H3(id="filename-display"),
                dbc.Row([
                    dbc.Col([
                            dcc.Graph(id="graph-draw",config={"modeBarButtonsToAdd": ["drawclosedpath","eraseshape"], "displaylogo":False},style={"width":"700px"}),],align="center"), #"drawcircle","drawopenpath",
                    dbc.Col(dbc.Spinner([
                        html.Img(src="",height=IMG_HEIGHT,id="mask-composite-image"),
                        html.Img(src="",height=IMG_HEIGHT,id="mask-image")
                    ],color="primary"),align="center"), 
                ]),
                html.Br(),
                dbc.Accordion([
                    dbc.AccordionItem([
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Sampling points per side"),
                                dbc.Input(id="sam-points-per-side",type="number",value=24,min=4,max=64,step=4),
                                dbc.FormText("More points detect finer objects but increase runtime roughly with the square of this value."),
                            ],md=4),
                            dbc.Col([
                                dbc.Label("Crop layers"),
                                dbc.Input(id="sam-crop-layers",type="number",value=0,min=0,max=2,step=1),
                                dbc.FormText("Use 1–2 layers to rerun SAM on image crops and find smaller objects. This can be much slower."),
                            ],md=4),
                            dbc.Col([
                                dbc.Label("Minimum mask area (pixels)"),
                                dbc.Input(id="sam-min-mask-area",type="number",value=100,min=0,step=50),
                                dbc.FormText("Lower this when small objects are missing; raise it to discard tiny masks."),
                            ],md=4),
                        ],className="g-3"),
                        html.Br(),
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Predicted quality threshold"),
                                dcc.Slider(id="sam-pred-iou-threshold",min=0,max=1,step=0.01,value=0.88,marks={0:"0",0.5:"0.5",1:"1"},tooltip={"placement":"bottom","always_visible":True}),
                                dbc.FormText("Lower values keep more candidate masks; higher values keep only SAM's higher-confidence masks."),
                            ],md=4),
                            dbc.Col([
                                dbc.Label("Stability threshold"),
                                dcc.Slider(id="sam-stability-threshold",min=0,max=1,step=0.01,value=0.95,marks={0:"0",0.5:"0.5",1:"1"},tooltip={"placement":"bottom","always_visible":True}),
                                dbc.FormText("Lower values keep less-stable masks and may recover missed objects, with more noise."),
                            ],md=4),
                            dbc.Col([
                                dbc.Label("Duplicate-mask threshold"),
                                dcc.Slider(id="sam-nms-threshold",min=0,max=1,step=0.05,value=0.70,marks={0:"0",0.5:"0.5",1:"1"},tooltip={"placement":"bottom","always_visible":True}),
                                dbc.FormText("Higher values retain more overlapping masks; lower values suppress more duplicates."),
                            ],md=4),
                        ],className="g-3"),
                        html.Br(),
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Maximum masks to keep"),
                                dbc.Input(id="sam-max-masks",type="number",value=100,min=1,max=500,step=10),
                                dbc.FormText("This limits the number displayed after generation; it does not reduce inference time."),
                            ],md=4),
                            dbc.Col([
                                dbc.Checklist(id="sam-replace-existing",options=[{"label":" Replace existing masks when regenerating","value":"replace"}],value=[],switch=True),
                                dbc.FormText("Replacement happens only after SAM finishes successfully."),
                            ],md=8,style={"paddingTop":"32px"}),
                        ],className="g-3"),
                    ],title="SAM generation settings")
                ],start_collapsed=True,style={"margin":"0 15px 15px 15px"}),
                html.Div([
                    dbc.Button("Segment Image with SAM",id="generate-sam-masks-button",color="primary",disabled=True,style={"marginLeft": "15px"}),
                    dbc.Button("Generate Composite Mask Image",id="generate-composite-image-button",style={"marginLeft": "15px"}),
                    dbc.Button("Generate Manual Mask",id="generate-manual-mask-button",style={"marginLeft": "15px"}),
                    dbc.Button("Save",id="save-button",style={"marginLeft": "15px"}),
                    dbc.Button("Delete All Masks",id="delete-all-masks-button",color="danger",disabled=True,style={"marginLeft": "15px"}),
                    dbc.Spinner(html.Div(id="sam-result",style={"display":"none"}),color="primary",size="sm",spinner_style={"marginLeft":"15px"}),
                    html.Div(id="sam-settings-save-status",style={"display":"none"}),
                    html.Div(id="delete-all-result",style={"display":"none"}),
                    dbc.Toast(id="sam-notify",header="SAM segmentation",dismissable=True,is_open=False,duration=10000,style={"position": "fixed", "top": 66, "right": 10},),
                    dbc.Toast(id="delete-all-notify",header="Masks deleted",dismissable=True,is_open=False,duration=10000,icon="danger",style={"position": "fixed", "top": 140, "right": 10},),
                    dbc.Toast(id="save-notify",header="File saved",dismissable=True,is_open=False,style={"position": "fixed", "top": 66, "right": 10},)
                ]),
                dcc.ConfirmDialog(id="delete-all-masks-confirm",message="Are you sure you want to delete all masks for this image? This cannot be undone."),
                html.Small("The first SAM run downloads the local ViT-B model (about 375 MB).",style={"marginLeft":"15px","color":"#666"}),
                html.Br(),
                dbc.Spinner([html.Div(children=[],id="new-mask-display")],color="primary"),
                html.Div(children=[],id="mask-display",className="float-container")
            ]),
        ]),

        # Data stores that are saved in the client's browser
        dcc.Store(id='mask-store'),  # the image masks loaded from the saved project archive
        dcc.Store(id="new-mask-store"), # the image masks generated during a session
        dcc.Store(id="drawings-store"), # non-polygon user drawing data
        dcc.Store(id='closed-paths-store'), # polygon masks draw on the image by the user
        dcc.Store(id="selected-project"), # the current project
        dcc.Store(id="selected-image"), # the current image being annotated within a project
        dcc.Store(id="mask-card-move-to-front"), # holding place for mask data being moved to the front
        dcc.Store(id="mask-move-to-front"), # the mask that goes along with the data being moved to the front
        dcc.Store(id="edit-button-polygon-data"), # polygon data converted from an existing mask
        dcc.Store(id="new-project-has-been-created"), # a flag to indicate if the user just created a new project
    ])
